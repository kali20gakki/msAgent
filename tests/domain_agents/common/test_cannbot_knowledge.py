import pytest

from domain_agents.common import cannbot_mcp as cannbot


def test_missing_payload_is_reported_by_discovery_tools(tmp_path, monkeypatch):
    monkeypatch.setattr(cannbot, "ROOT", tmp_path / "absent")
    assert "知识库缺失" in cannbot.list_skills()
    assert "知识库缺失" in cannbot.search("tiling")
    assert "知识库缺失" in cannbot.read_skill("tiling")


def test_invalid_explicit_knowledge_directory_is_not_silently_replaced(tmp_path, monkeypatch):
    path = tmp_path / "not-installed"
    monkeypatch.setenv("CANNBOT_SKILLS_DIR", str(path))
    assert cannbot._resolve_root() == path.resolve()


def test_long_reference_can_be_read_in_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(cannbot, "ROOT", tmp_path)
    (tmp_path / "long.md").write_text("\n".join(f"line-{n}" for n in range(1, 505)), encoding="utf-8")
    text = cannbot.read_file("long.md", start_line=401)
    assert "line-401" in text and "line-504" in text
    assert "line-400\n" not in text
    assert "start_line=401" in cannbot.read_file("long.md")


def test_sibling_prefix_does_not_escape_knowledge_root(tmp_path, monkeypatch):
    root = tmp_path / "knowledge"
    root.mkdir()
    (root / "SKILL.md").write_text("name: test", encoding="utf-8")
    sibling = tmp_path / "knowledge-private"
    sibling.mkdir()
    (sibling / "SKILL.md").write_text("private", encoding="utf-8")
    monkeypatch.setattr(cannbot, "ROOT", root)
    with pytest.raises(ValueError):
        cannbot.read_file("../knowledge-private/SKILL.md")
    with pytest.raises(ValueError):
        cannbot.list_skills("../knowledge-private")
