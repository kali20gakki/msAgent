"""Shared Skill groups, directory discovery and legacy selection interoperate."""

import json
from pathlib import Path

import pytest
import yaml
from jsonschema import Draft202012Validator

from domain_agents.common.agent_sdk import AgentConfig
from domain_agents.common.agent_sdk.config import CONFIG_SCHEMA
from domain_agents.common.agent_sdk.skills import materialize_skills


def make_skill(directory):
    directory.mkdir(parents=True)
    (directory / "SKILL.md").write_text(
        "---\nname: original-name\ndescription: Test skill\n---\nRead references/guide.txt",
        encoding="utf-8",
    )
    (directory / "references").mkdir()
    (directory / "references" / "guide.txt").write_text("Evidence", encoding="utf-8")
    return directory / "SKILL.md"


def configuration(tmp_path, entries, groups=None):
    config_dir = tmp_path / ".tuner"
    config_dir.mkdir(exist_ok=True)
    document = {
        "version": 1,
        "backends": {"claude": {}},
        "skill_roots": groups or {},
        "roles": {
            "kernel": {"system_prompt": {"inline": "Inspect"}, "skills": entries}
        },
    }
    path = config_dir / "agent-sdk.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return path, document


def test_group_selection_discovery_order_dedup_and_plugin(tmp_path, monkeypatch):
    root = tmp_path / "skills"
    operator = make_skill(root / "operator" / "ops-performance-tuning")
    alpha = make_skill(root / "tuner" / "alpha")
    zeta = make_skill(root / "tuner" / "zeta")
    # 文档目录和更深的示例不应被当作 Skill 自动授予。
    (root / "tuner" / "references").mkdir()
    make_skill(root / "tuner" / "examples" / "nested")
    path, _ = configuration(
        tmp_path,
        [
            "operator:ops-performance-tuning",
            "tuner:zeta",
            "tuner:*",
            "tuner:*",
            "../skills/tuner/alpha/SKILL.md",
        ],
        {"operator": "../skills/operator", "tuner": "../skills/tuner"},
    )
    other = tmp_path / "candidate"
    other.mkdir()
    monkeypatch.chdir(other)
    role = AgentConfig.load(path).resolve_role("kernel")
    assert [(skill.id, skill.path) for skill in role.skills] == [
        ("ops-performance-tuning", operator),
        ("zeta", zeta),
        ("alpha", alpha),
    ]
    assert role.skills[0].aliases == ("operator:ops-performance-tuning",)
    assert role.skills[1].aliases == ("tuner:zeta",)
    assert role.skills[2].aliases == ("tuner:alpha",)
    bound = role.bind()
    plugins, names = materialize_skills(bound.skills, tmp_path / "trace")
    assert names == [
        "role-skills:ops-performance-tuning",
        "role-skills:zeta",
        "role-skills:alpha",
    ]
    plugin = Path(plugins[0]["path"])
    assert (
        json.loads((plugin / ".claude-plugin/plugin.json").read_text())["name"]
        == "role-skills"
    )
    assert (plugin / "skills/alpha/references/guide.txt").read_text() == "Evidence"
    assert "name: alpha" in (plugin / "skills/alpha/SKILL.md").read_text()
    assert "name: original-name" in alpha.read_text()


def test_paths_legacy_aliases_and_shared_groups(tmp_path, monkeypatch):
    source = make_skill(tmp_path / "skills" / "guide")
    monkeypatch.setenv("FIXTURE_SKILL_ROOT", str(source.parent.parent))
    path, document = configuration(
        tmp_path,
        [
            str(source.parent),
            "../skills/guide/SKILL.md",
            {"id": "guide", "path": "../skills/guide"},
        ],
        {"shared": "${FIXTURE_SKILL_ROOT}"},
    )
    document["roles"]["reviewer"] = {
        "system_prompt": {"inline": "Review"},
        "skills": ["shared:guide"],
    }
    document["roles"]["kernel"]["subagents"] = {"reviewer": "Review evidence"}
    document["roles"]["empty"] = {"system_prompt": {"inline": "No skills"}}
    config = AgentConfig(path, document)
    role = config.resolve_role("kernel").bind()
    assert [(s.id, s.path) for s in role.skills] == [("guide", source)]
    assert [(s.id, s.path) for s in role.subagents["reviewer"].skills] == [(s.id, s.path) for s in role.skills]
    assert role.subagents["reviewer"].skills[0].aliases == ("shared:guide",)
    assert config.resolve_role("empty").skills == ()
    # 旧格式仍可为同一文件配置显式别名。
    document["roles"]["kernel"]["skills"] = [
        {"id": "renamed", "path": "../skills/guide/SKILL.md"}
    ]
    assert AgentConfig(path, document).resolve_role("kernel").skills[0].id == "renamed"


def test_group_aliases_merge_without_registering_duplicate_skills(tmp_path):
    source = make_skill(tmp_path / "skills" / "guide")
    path, _ = configuration(
        tmp_path, ["../skills/guide", "one:guide", "two:*", "one:guide"],
        {"one": "../skills", "two": "../skills"},
    )
    skills = AgentConfig.load(path).resolve_role("kernel").skills
    assert len(skills) == 1
    assert skills[0].path == source
    assert skills[0].aliases == ("one:guide", "two:guide")
    _, names = materialize_skills(skills, tmp_path / "trace")
    assert names == ["role-skills:guide"]


def test_discovery_is_sorted_and_reloaded(tmp_path):
    make_skill(tmp_path / "skills" / "zeta")
    make_skill(tmp_path / "skills" / "alpha")
    path, _ = configuration(tmp_path, ["shared:*"], {"shared": "../skills"})
    assert [s.id for s in AgentConfig.load(path).resolve_role("kernel").skills] == [
        "alpha",
        "zeta",
    ]
    make_skill(tmp_path / "skills" / "beta")
    assert [s.id for s in AgentConfig.load(path).resolve_role("kernel").skills] == [
        "alpha",
        "beta",
        "zeta",
    ]


@pytest.mark.parametrize(
    "entries",
    [
        ["one:guide", "two:guide"],
        ["one:*", "two:*"],
        [
            {"id": "guide", "path": "../one/guide"},
            {"id": "guide", "path": "../two/guide"},
        ],
    ],
)
def test_same_id_from_different_files_is_rejected(tmp_path, entries):
    make_skill(tmp_path / "one" / "guide")
    make_skill(tmp_path / "two" / "guide")
    path, _ = configuration(tmp_path, entries, {"one": "../one", "two": "../two"})
    with pytest.raises(ValueError, match="Conflicting skill ID guide"):
        AgentConfig.load(path)


@pytest.mark.parametrize(
    ("entry", "error"),
    [
        ("unknown:guide", "Unknown skill group"),
        ("shared:absent", "Skill must point to SKILL.md"),
        ("shared:*", "No skills found"),
        ("shared:../guide", "Invalid skill selector"),
        ("shared:g*", "Invalid skill selector"),
        ("../absent", "Skill must point to SKILL.md"),
    ],
)
def test_selection_errors_fail_when_loading(tmp_path, entry, error):
    (tmp_path / "skills").mkdir()
    path, _ = configuration(tmp_path, [entry], {"shared": "../skills"})
    with pytest.raises(ValueError, match=error):
        AgentConfig.load(path)


def test_group_root_must_exist_even_when_unused(tmp_path):
    path, _ = configuration(tmp_path, [], {"unused": "../absent"})
    with pytest.raises(ValueError, match="must point to an existing directory"):
        AgentConfig.load(path)


def test_invalid_directory_name_can_be_renamed_explicitly(tmp_path):
    make_skill(tmp_path / "skills" / "Bad_Name")
    path, document = configuration(tmp_path, ["../skills/Bad_Name"])
    with pytest.raises(ValueError, match="Invalid skill ID"):
        AgentConfig.load(path)
    document["roles"]["kernel"]["skills"] = [
        {"id": "valid-name", "path": "../skills/Bad_Name"}
    ]
    assert (
        AgentConfig(path, document).resolve_role("kernel").skills[0].id == "valid-name"
    )
    document["skill_roots"] = {"shared": "../skills"}
    document["roles"]["kernel"]["skills"] = ["shared:*"]
    with pytest.raises(ValueError, match="Invalid skill ID"):
        AgentConfig(path, document)


@pytest.mark.parametrize(
    "change",
    [
        {"skill_roots": {"bad:name": "../skills"}},
        {"skill_roots": {"shared": ["../skills"]}},
        {"skills": [""]},
        {"skills": [123]},
        {"skills": [{"path": "../skills"}]},
        {"skills": [{"id": "guide", "path": "../skills", "typo": True}]},
    ],
)
def test_schema_rejects_malformed_skill_configuration(tmp_path, change):
    path, document = configuration(tmp_path, [])
    if "skills" in change:
        document["roles"]["kernel"].update(change)
    else:
        document.update(change)
    assert not Draft202012Validator(CONFIG_SCHEMA).is_valid(document)
    with pytest.raises(ValueError):
        AgentConfig(path, document)


def test_kernel_role_materializes_fusion_skill(tmp_path):
    from domain_agents.common.agent_sdk.config import AgentConfig
    from domain_agents.common.agent_sdk.skills import materialize_skills

    root = Path(__file__).parents[4]
    config = root / 'src/domain_agents/kernel/agent-sdk.yaml'
    role = AgentConfig.load(config).resolve_role('kernel')
    selected = tuple(skill for skill in role.skills if skill.id == 'operator-fusion-analysis')
    assert len(selected) == 1
    plugins, names = materialize_skills(selected, tmp_path)
    assert names == ['role-skills:operator-fusion-analysis']
    skill_root = Path(plugins[0]['path']) / 'skills/operator-fusion-analysis'
    for relative in [
        'scripts/fusion_candidate.py',
        'assets/chain.schema.json',
        'assets/development-brief.template.md',
        'references/input-contract.md',
        'references/fusion-methodology.md',
        'references/fusion-patterns.md',
        'references/fusion-practices.md',
        'references/fusion-validation.md',
        'references/AMD-AGI-MIT.txt',
    ]:
        assert (skill_root / relative).is_file()
        assert (skill_root / relative).read_bytes() == (selected[0].path.parent / relative).read_bytes()
    assert 'operator-fusion-analysis' in role.system_prompt
