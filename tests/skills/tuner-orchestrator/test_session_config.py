"""claude 会话配置三件套测试（SB1-3 角色迁移）。

旧底座钉在 ``test_agent_tools.py`` 的「调起前置条件」六条（角色 yml 存在/
指向自述/放行 run_tool/default: false…）随 yml 退役；本文件钉的是 claude
底座的对应面——三件套由 ``agents/session_config.py`` 单点拼装：

1. **system prompt**：角色说明（包内 ``prompts/roles/<role>.md``）＋已挂载
   skill 路径＋收尾回账教学；收尾教学五字段单源自 ``im.HANDOFF_NOTE_FIELDS``
   （与 UPDATE_NOTE 门禁同一份判据——这里教歪了，校验器就按无回账处理）。
2. **skills**：按 ``RoleSpec.skills`` 模式解析（类目:名、``*`` 通配）、物化进
   ``<run_dir>/.claude/skills/`` 且整表重同步（上一角色残留即刻失效）。
3. **permissions**：按角色的内置工具配给——analyst 无 shell 无写、operator
   树面＋测量经 ``run_test``、critic 零工具（连只读面也禁）。

装载面另钉两条（SB1-4）：**清场边界**＝重同步只清「角色物化得出来的名字」
（脊柱装的 /tuner 监控壳与人放目录不猜来历、一律不动）；**监控壳装载**＝
``materialize_monitor_skill`` 幂等、fail-soft、绝不清场，包内落点在独立的
``monitor`` 类目（角色模式领不走）。

旗标名/通配语义/headless 装载行为属 SB1-6 装机面实测；本文件钉的是
**内容与结构**（哪些工具在 deny 名单、哪份文件进 prompt、哪个 skill 进哪个
角色的目录）——实测回来若要改旗标拼装，断言改起来也是这里单点。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from msagent.tuner_orchestrator.agents import prompts as pp
from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents import session_config as sc
from msagent.tuner_orchestrator.intents import model as im
from msagent.tuner_orchestrator.phases import handlers
from msagent.skills.factory import SkillFactory


# ---------------------------------------------------------------- 夹具


def _fake_packs(tmp_path: Path) -> Path:
    """造一个假 skill 包根：三类目＋根层（default 类）＋两个不该被选中的杂项。

    目录名/SKILL.md 的形状与真包同构（类目目录下每 skill 一目录一 SKILL.md；
    根层目录直贴 SKILL.md 归 default 类）。
    """
    entries = [
        # analyst 面（yml 迁移清单里的具名项）
        "tuner/hotspot-op-attribution/SKILL.md",
        "tuner/glue-waste-elimination/SKILL.md",
        "tuner/triton-pattern-cards/SKILL.md",
        # operator 面（yml 迁移清单里的具名项）
        "tuner/ascend-op-rebuild/SKILL.md",
        "tuner/vllm-operator-e2e-test/SKILL.md",
        "tuner/operator-accuracy-suite-generator/SKILL.md",
        "tuner/operator-performance-suite-generator/SKILL.md",
        "operator/ops-performance-tuning/SKILL.md",
        "operator/msot-msopprof-operator-profiler/SKILL.md",
        "operator/mssanitizer-basic-usage/SKILL.md",
        "operator/msdebug-basic-usage/SKILL.md",
        "operator/mstx-report-soft-sync/SKILL.md",
        # 通配类目
        "basic/some-basic-skill/SKILL.md",
        "profiler/comm-analysis/SKILL.md",
        # 根层＝default 类
        "root-level-skill/SKILL.md",
        # 人面监控壳：独立 monitor 类目——角色模式（default:* 等）领不走它
        "monitor/tuner/SKILL.md",
        # 不该被任何角色选中：登记它防「全选」退化
        "tuner/untuned-experiment/SKILL.md",
        "operator/extra-operator-skill/SKILL.md",
        # 不是 skill 的目录（无 SKILL.md）：不得按名混入
        "tuner/docs-only/notes.md",
    ]
    root = tmp_path / "skills"
    for rel in entries:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"# {rel}\n", encoding="utf-8")
    return root


@pytest.fixture
def packs(tmp_path: Path, monkeypatch):
    """假 skill 包根接管 ``_packs_root``——本文件不测真包内容（真包随仓演进，
    断言具名 skill 会脆），测的是**模式语言与角色配给**。"""
    root = _fake_packs(tmp_path)
    monkeypatch.setattr(sc, "_packs_root", lambda: root)
    yield root


# ---------------------------------------------------------------- 角色说明（前置条件）


def test_every_role_resolves_its_own_prompt_file():
    """三个角色的说明文件都真实可读——这条错了的表现是空 prompt 起会话、
    角色裸奔干活（旧底座同位用例是「配置文件存在」）。"""
    for role in ("analyst", "operator", "critic"):
        spec = reg.role_spec(role)
        assert spec is not None
        assert sc.system_prompt_text(role), f"{role} 的角色说明读不出来"


def test_system_prompt_carries_the_role_file(packs):
    """prompt 正文＝角色 md 原文开头＋skill 路径节＋收尾教学，顺序如此——
    角色说明先立纪律，路径节给工作材料，收尾教学最后压阵。"""
    text = sc.system_prompt_text("analyst")
    assert text.startswith("# analyst - 归因角色")
    assert ".claude/skills/hotspot-op-attribution/SKILL.md" in text
    assert "## 会话收尾：结构化回账" in text


def test_closing_teaching_names_exactly_the_five_fields(packs):
    """收尾教学点名的字段集＝``im.HANDOFF_NOTE_FIELDS`` 单源——再抄一遍就会
    与校验器漂移，教歪的字段会被校验器拒收，等于白教。"""
    text = sc.system_prompt_text("operator")
    for field in im.HANDOFF_NOTE_FIELDS:
        assert field in text, f"收尾教学漏教 {field}"


def test_critic_prompt_carries_no_closing_teaching(packs):
    """critic 不教收尾回账：它的输出契约是 VERDICT/REASON 两行，随调起提示词
    走（``runner._critic_prompt``）——教第二套只会互相顶掉。"""
    text = sc.system_prompt_text("critic")
    assert text.startswith("# critic - 合入门禁角色")
    assert "handoff_memory" not in text


# ---------------------------------------------------------------- skill 解析与物化


def test_analyst_face_matches_its_patterns(packs):
    """analyst：具名 tuner 三件＋basic/profiler 通配命中；operator 类目与
    operator 面 tuner skill 不混入（「无 shell 的 analyst」连材料面也不该有
    operator 的工作手册）；无 SKILL.md 的目录不按名混入。"""
    names = {p.name for p in sc.skills_for_role("analyst")}
    assert "hotspot-op-attribution" in names
    assert "glue-waste-elimination" in names
    assert "triton-pattern-cards" in names
    assert "some-basic-skill" in names
    assert "comm-analysis" in names
    assert "root-level-skill" in names  # default:* 兜根层
    assert "ascend-op-rebuild" not in names
    assert "ops-performance-tuning" not in names
    assert "extra-operator-skill" not in names
    assert "untuned-experiment" not in names


def test_operator_face_matches_its_explicit_list(packs):
    """operator：显式清单逐项在场（yml 迁移时刻意撤掉 operator:* 通配——
    「避免 Operator 侧演进隐式改变本角色能力面」），清单外的 operator 新
    skill 不自动混入；basic/default 通配照常。"""
    names = {p.name for p in sc.skills_for_role("operator")}
    expected = {
        "ops-performance-tuning",
        "msot-msopprof-operator-profiler",
        "mssanitizer-basic-usage",
        "msdebug-basic-usage",
        "mstx-report-soft-sync",
        "ascend-op-rebuild",
        "vllm-operator-e2e-test",
        "operator-accuracy-suite-generator",
        "operator-performance-suite-generator",
        "some-basic-skill",
        "root-level-skill",
    }
    assert expected <= names
    assert "extra-operator-skill" not in names  # 清单外不隐式混入
    assert "hotspot-op-attribution" not in names  # analyst 的手册不混入


def test_critic_declares_no_skills(packs):
    """critic 零 skill：证据全在提示词里，材料面也是通道面。"""
    assert sc.skills_for_role("critic") == []


def test_missing_packs_root_is_an_absent_not_a_crash(tmp_path, monkeypatch):
    """skill 包根解析不出＝skill 面整体缺席（空清单＋告警），不是崩——参考
    材料缺席不该拦会话。"""
    monkeypatch.setattr(sc, "_packs_root", lambda: None)
    assert sc.skills_for_role("analyst") == []


def test_prepare_session_materializes_and_resyncs(packs, tmp_path):
    """物化＝该角色此刻该有的集合：先 analyst 后 operator，上一角色的剩余
    （analyst-only 的 skill）即刻失效删除、双方共享的照常在——「每次调起
    全新会话」的零残留纪律在材料面上的形状。"""
    run_dir = tmp_path / "run"
    target = run_dir / ".claude" / "skills"
    sc.prepare_session("analyst", run_dir)
    assert (target / "hotspot-op-attribution" / "SKILL.md").is_file()
    assert (target / "ascend-op-rebuild" / "SKILL.md").exists() is False
    # 内容真拷贝（不是只建目录）
    body = (target / "hotspot-op-attribution" / "SKILL.md").read_text(
        encoding="utf-8"
    )
    assert body.startswith("# tuner/hotspot-op-attribution")

    sc.prepare_session("operator", run_dir)
    assert (target / "ascend-op-rebuild" / "SKILL.md").is_file()
    # analyst-only 的剩余被清场；两者共享的 glue-waste 仍在
    assert (target / "hotspot-op-attribution").exists() is False
    assert (target / "glue-waste-elimination" / "SKILL.md").is_file()
    # 重复同步幂等
    sc.prepare_session("operator", run_dir)
    assert (target / "ascend-op-rebuild" / "SKILL.md").is_file()


def test_prepare_session_skips_roles_without_skills(packs, tmp_path):
    """critic 不物化也不清场——它的会话不落在这个目录上，动了越界。"""
    run_dir = tmp_path / "run"
    sc.prepare_session("critic", run_dir)
    assert not (run_dir / ".claude" / "skills").exists()


def test_taught_skill_names_are_materialized_for_their_phase(packs, tmp_path):
    """提示词教读的 skill 必须在该相位角色的物化集合里——SKILL_BY_PHASE
    （教学面）×RoleSpec.skills（配给面）×materialization（装载面）三处漂移
    的任何一处，表现都是「教它读一份它没有的文件」。"""
    run_dir = tmp_path / "run"
    for phase, names in pp.SKILL_BY_PHASE.items():
        role = reg.role_for_phase(phase)
        assert role is not None
        sc.prepare_session(role, run_dir)
        materialized = {
            p.name for p in (run_dir / ".claude" / "skills").iterdir()
        }
        for name in names:
            assert name in materialized, (
                f"{phase} 教读 skill「{name}」，但角色 {role} 的会话目录里没有"
                f"（物化：{sorted(materialized)}）"
            )


# ---------------------------------------------------------------- 监控壳装载（SB1-4）


def test_monitor_skill_is_shipped_in_the_package():
    """包内真有 /tuner 且 frontmatter 名字对上调起名——人面入口不是死链。
    （真包面：夹具测不到结构性在场。）"""
    root = sc._packs_root()
    assert root is not None, "skill 包根解析不出——包结构前提塌了"
    skill = root / "monitor" / "tuner" / "SKILL.md"
    assert skill.is_file(), "监控壳 skill 不在包内（/tuner 入口死链）"
    front = SkillFactory.parse_frontmatter(skill.read_text(encoding="utf-8"))
    assert front.get("name") == "tuner"


def test_no_role_can_adopt_the_monitor_skill(packs):
    """监控壳独立 monitor 类目＝角色模式领不走它——放进角色可见并集，重
    同步会把人面 skill 从 run 目录清走、还会被塞进每个角色会话。"""
    owned = {
        path.name for role in sc.SESSION_ROLES for path in sc.skills_for_role(role)
    }
    assert "tuner" not in owned


def test_materialize_monitor_skill_copies_and_refreshes(packs, tmp_path):
    """物化＝单 skill 内容刷新：拷进 run 目录、随包内容更新、幂等，且绝
    不清场（删除面归角色重同步所有）。"""
    run_dir = tmp_path / "run"
    sc.materialize_monitor_skill(run_dir)
    target = run_dir / ".claude" / "skills" / "tuner"
    assert (target / "SKILL.md").is_file()
    # 包内容更新后重物化，目录跟到新内容（skill 包随装机演进）
    (packs / "monitor" / "tuner" / "SKILL.md").write_text(
        "# 新版监控壳\n", encoding="utf-8"
    )
    sc.materialize_monitor_skill(run_dir)
    assert (target / "SKILL.md").read_text(encoding="utf-8") == "# 新版监控壳\n"
    # 旁边的人放目录不受牵连
    (run_dir / ".claude" / "skills" / "human-note").mkdir()
    sc.materialize_monitor_skill(run_dir)
    assert (run_dir / ".claude" / "skills" / "human-note").is_dir()


def test_materialize_monitor_skill_is_fail_soft_when_absent(tmp_path, monkeypatch):
    """包缺席（根解析不出/类目缺席）＝告警放行：监控壳是运维面，缺席不拦
    run 起跑，也不留半个目录。"""
    monkeypatch.setattr(sc, "_packs_root", lambda: None)
    sc.materialize_monitor_skill(tmp_path)
    assert not (tmp_path / ".claude").exists()
    empty = tmp_path / "empty-skills"
    empty.mkdir()
    monkeypatch.setattr(sc, "_packs_root", lambda: empty)
    sc.materialize_monitor_skill(tmp_path)
    assert not (tmp_path / ".claude").exists()


def test_role_resync_spares_foreign_dirs_and_prunes_stale_role_skills(packs, tmp_path):
    """清场按「角色物化得出来的名字」划界：上一角色的残留删（零残留纪律
    不破），脊柱装的监控壳与人放的目录不动——两个写者各清各的账。"""
    run_dir = tmp_path / "run"
    target = run_dir / ".claude" / "skills"
    sc.prepare_session("analyst", run_dir)
    sc.materialize_monitor_skill(run_dir)
    (target / "human-note").mkdir()
    sc.prepare_session("operator", run_dir)
    # analyst-only 的 skill 是角色账内残留——清
    assert not (target / "hotspot-op-attribution").exists()
    # 并集之外的名字不猜来历、一律不动
    assert (target / "tuner" / "SKILL.md").is_file()
    assert (target / "human-note").is_dir()
    # operator 自己的集合照常物化
    assert (target / "ascend-op-rebuild" / "SKILL.md").is_file()


# ---------------------------------------------------------------- 工具配给（permissions）


def _allowed(role: str) -> set[str]:
    argv = sc.session_argv(role)
    return set(argv[argv.index("--allowedTools") + 1].split(","))


def _denied(role: str) -> set[str]:
    argv = sc.session_argv(role)
    return set(argv[argv.index("--disallowedTools") + 1].split(","))


def test_analyst_face_is_shellless_and_writeless():
    """「无 shell 的 analyst」纪律的 claude 侧：写面与 shell 全在 deny 名单
    ——分析计算的放宽在 ``analysis_run`` 沙箱（MCP 工具），不在通用工具。"""
    denied = _denied("analyst")
    assert {"Bash", "Edit", "Write", "MultiEdit", "NotebookEdit"} <= denied
    assert {"WebFetch", "WebSearch"} <= denied  # 不出网
    assert not {"Edit", "Write"} & _allowed("analyst")


def test_operator_face_is_tree_plus_measurement():
    """operator：树面放行（Edit/Write）、Bash 仍禁——测量经 ``run_test``
    （MCP 工具）触发，shell 自跑的数字与基线不同口径。"""
    assert {"Edit", "Write"} <= _allowed("operator")
    assert "Bash" in _denied("operator")
    assert "Edit" not in _denied("operator")


def test_critic_denies_even_the_read_face():
    """critic 零工具到只读面：构造性独立不靠自觉——claude 自带的只读工具
    （缺省放行的那组）全数进 deny 名单；放行名单整体缺席（不给空旗标）。"""
    denied = _denied("critic")
    assert {"Bash", "Edit", "Write", "Read", "Glob", "Grep", "Skill"} <= denied
    argv = sc.session_argv("critic")
    assert "--allowedTools" not in argv  # 无可放行即不出旗标，不传空名单


def test_session_roles_gate_matches_the_handoff_roles():
    """每个承接交接阶段的角色都能开会话——缺一个的话，那个阶段开了自动调起
    也起不来（旧底座同位用例的迁移）。"""
    for phase in handlers.HANDOFF_PHASES:
        role = reg.role_for_phase(phase)
        assert role in sc.SESSION_ROLES, f"{phase} 的角色 {role} 不开会话"


def test_session_argv_lays_out_the_three_pieces(packs):
    """旗标段结构：append-system-prompt（角色说明）→allowedTools（mcp__tuner
    整服＋角色写面）→disallowedTools→setting-sources project（隔离脊柱机器
    的用户级设置——装配面确定性）。critic 不挂 --mcp-config，allowedTools
    里不得有 mcp__tuner（名单里带一个不存在的服只会误导）。"""
    argv = sc.session_argv("analyst")
    assert argv[0] == "--append-system-prompt"
    assert argv[1].startswith("# analyst - 归因角色")
    assert argv[argv.index("--setting-sources") + 1] == "project"
    allowed = _allowed("analyst")
    assert "mcp__tuner" in allowed
    assert "mcp__msprof-mcp" in allowed  # 外部 MCP 服整服放行
    assert "mcp__cannbot-skills" in allowed
    critic_argv = sc.session_argv("critic")
    assert "--allowedTools" not in critic_argv  # critic 无任何 MCP 服与写面
    assert critic_argv.index("--append-system-prompt") < critic_argv.index(
        "--disallowedTools"
    )


# ---------------------------------------------------------------- 外部 MCP 服


def test_external_mcp_servers_translate_the_enabled_stdio_face():
    """包内 config.mcp.json 的启用 stdio 服译成 claude 的 mcp-config 形态；
    禁用项（tavily）与框架专属键不迁移；critic 拿不到任何外部服。"""
    servers = sc.external_mcp_servers("analyst")
    assert set(servers) == {"msprof-mcp", "cannbot-skills"}
    for name, cfg in servers.items():
        assert cfg["type"] == "stdio"
        assert cfg["command"], f"{name} 没给命令"
    assert "tavily-mcp" not in servers
    assert sc.external_mcp_servers("critic") == {}
