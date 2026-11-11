"""claude 会话配置三件套（SB1-3 角色迁移）。

角色定义与 msagent agent 框架解耦后的落点。旧底座把角色装成框架 agent
（``TunerAnalyst.yml`` 等：prompt 装配、``run_tool`` 目录注入、skill 目录过滤
全在框架手里）；claude 底座下这些全数迁成**会话配置三件套**，由本模块单点
拼装、runner seam 一处接线，角色 yml 随迁退役：

1. **system prompt**——角色说明即 ``--append-system-prompt`` 的正文，内容来自
   包内 ``resources/configs/default/prompts/roles/<role>.md``
   （``RoleSpec.prompt_sources`` 指路，与旧配置同一份文件、零内容搬家）。
   **append 而非 replace**：claude 自带的工具使用纪律是会话能干活的前提，
   整段替换会把「怎么用工具」一并剥掉。旧配置的
   ``prompts/suffixes/environments.md`` 环境块随迁退役——claude 会话自带
   同款环境节（cwd/平台/日期），两份只会漂移。
2. **skills**——按 ``RoleSpec.skills`` 的模式清单（旧 yml skills patterns
   迁移后的单一事实源）从 skill 包根（``SkillFactory`` 单源解析）把**本角色
   可见的 skill 目录物化**进 ``<run_dir>/.claude/skills/``：claude 以项目
   skill 发现（会话 cwd＝run 目录），角色说明同步给出文件相对路径——
   ``Read`` 直读兜底，skill 机制在 headless 会话的装载行为不成为单点依赖。
   每次开会话**整表重同步**：角色交替调起时上一角色的剩余 skill 即刻失效，
   与「每次调起全新会话」同一条零残留纪律。
3. **permissions**——按角色 allowlist 的 CLI 旗标。**MCP 侧的真门在脊柱**：
   ``session_tools`` 按角色声明×绑定在场性裁决工具可见性（``mcp__tuner``
   整服放行即可）；CLI 旗标只配 claude 的**内置工具面**——analyst 无
   Bash/Edit/Write（「无 shell 的 analyst」纪律随迁：分析计算走
   ``analysis_run`` 沙箱，不走 shell）、operator 树面（Edit/Write）＋测量经
   ``run_test`` 触发而 Bash 仍禁（度量主权）、critic 零工具（构造性独立：
   连只读面也禁——证据全在提示词里，多任何一条通道都会侵蚀独立性）。

外部 MCP 服（msprof-mcp / cannbot-skills，旧角色 yml 的 ``mcp:`` patterns）
按包内 ``config.mcp.json`` 的启用项译成 claude 的 ``--mcp-config`` 形态，
随脊柱 server 一并进会话配置（:func:`external_mcp_servers`）。

本模块同时持有 **``.claude/skills/`` 目录的装载纪律**：角色会话经
:func:`prepare_session` 按角色集合整表重同步（清场只清角色物化得出来的
名字）、脊柱起跑面经 :func:`materialize_monitor_skill` 装人面监控壳
``/tuner``（SB1-4——驱动形态 A：脊柱自驱跑到底，/tuner 只是监控壳，
不进控制链路）。

**旗标面实测注记（SB1-6 装机三查）**：``--append-system-prompt`` /
``--allowedTools`` / ``--disallowedTools`` / ``--setting-sources`` 的旗名、
通配语义（``mcp__tuner`` 整服形式）、headless 下项目 skill 与项目设置的
装载行为、缺省放行的只读工具集，皆属装机面实测项；实测修正落回本模块单点
（本模块是角色旗标的唯一产地，runner 不另拼第二处）。
"""

from __future__ import annotations

import fnmatch
import json
import logging
import shutil
from importlib.resources import files
from pathlib import Path
from typing import Any

from msagent.skills.factory import SkillFactory
from msagent.tuner_orchestrator.agents import registry as reg
from msagent.tuner_orchestrator.agents.spine_mcp import SERVER_NAME
from msagent.tuner_orchestrator.intents import model as im

__all__ = [
    "SESSION_ROLES",
    "external_mcp_servers",
    "materialize_monitor_skill",
    "prepare_session",
    "session_argv",
    "skills_for_role",
    "system_prompt_text",
]

_log = logging.getLogger("msagent.tuner.session_config")

# 可开脊柱 MCP 会话的角色门（run_agent 的调起门；critic 走 build_critic 的
# 无工具一次性审查——它有三件套配置，但没有会话工具面）。
SESSION_ROLES: frozenset[str] = frozenset({"analyst", "operator"})

# 人面监控壳 /tuner 的包内落点（skills 包根下 ``monitor`` 类目、skill 名
# ``tuner``）。**不放 ``tuner`` 类目根上**：类目是角色 skill 的容器（analyst/
# operator 按 ``tuner:*`` 等模式匹配其子项），SKILL.md 落在类目根会把整个
# 类目变成一枚「根层 skill」——角色的 ``default:*`` 模式会把监控壳领进每个
# 角色会话，物化还会连类目整树拷贝。独立 ``monitor`` 类目＝人面 skill 的家，
# 角色模式一律不覆盖。
_MONITOR_SKILL_CATEGORY = "monitor"
_MONITOR_SKILL_NAME = "tuner"

# claude 内置工具面的角色配给（allowed＝额外放行的写面；只读面 headless 缺省
# 放行，不在此列）。真工具门（emit_intent 等九件）在脊柱 MCP 一侧按角色裁决，
# 此处只配 claude 自带工具——两道门各管一层，不重复裁决。
_ALLOWED_BUILTIN_TOOLS: dict[str, tuple[str, ...]] = {
    # analyst：无 shell、无文件写（分析实验走 analysis_run 沙箱）
    "analyst": (),
    # operator：树面（编辑工程仓原地）＋测量经 run_test 触发，Bash 仍禁
    "operator": ("Edit", "Write"),
    # critic：零工具——不给任何放行
    "critic": (),
}

# 明令禁掉的内置工具面。deny 优先于 allow，是各角色最硬的一道线；critic 的
# 清单连只读面一并禁（证据作为输入直书提示词，构造性独立不靠自觉）。
_DENIED_BUILTIN_TOOLS: dict[str, tuple[str, ...]] = {
    "analyst": (
        "Bash", "Edit", "Write", "MultiEdit", "NotebookEdit",
        "WebFetch", "WebSearch",
    ),
    "operator": ("Bash", "WebFetch", "WebSearch"),
    "critic": (
        "Bash", "Edit", "Write", "MultiEdit", "NotebookEdit",
        "Read", "Glob", "Grep", "LS", "WebFetch", "WebSearch",
        "Task", "Agent", "Skill", "TodoWrite", "BashOutput", "KillShell",
    ),
}


def _role_spec(role: str) -> reg.RoleSpec:
    """入：``role`` 角色名。出：装配描述；未知角色抛 ValueError（配置期错误，
    不该被静默吞成「空配置跑起来」。）"""
    spec = reg.role_spec(role)
    if spec is None:
        raise ValueError(f"未知角色：{role}")
    return spec


def _packs_root() -> Path | None:
    """出：skill 包根目录；解析不出为 None（skill 面整体缺席，不致命）。

    与 :meth:`SkillFactory.get_default_skills_dir` 同源：检出树的 ``skills/``
    优先、wheel 内 ``resources/skills`` 兜底——本模块不复制解析规则，
    两份必漂移，而漂移的那份一定是没人维护的那份。
    """
    root = SkillFactory.get_default_skills_dir()
    return root if root.is_dir() else None


def skills_for_role(role: str) -> list[Path]:
    """入：``role`` 角色名。出：该角色可见的 skill 源目录（按名排序）。

    匹配语言＝旧 skills patterns 原样迁移：``category:name``，``*`` 通配。
    类目取 skill 目录的祖父层名（根层 skill 归 ``default`` 类）——与
    ``SkillFactory._load_skill_file`` 的类目判定同一条规则。
    """
    spec = _role_spec(role)
    if not spec.skills:
        return []
    root = _packs_root()
    if root is None:
        _log.warning("skill 包根解析不出（%s）——本会话 skill 面缺席", role)
        return []
    matched: list[tuple[str, Path]] = []
    for skill_dir in sorted(root.iterdir()):
        if not skill_dir.is_dir() or skill_dir.name.startswith("."):
            continue
        if (skill_dir / "SKILL.md").is_file():
            # 根层 skill（SKILL.md 直贴包根）归 default 类——与 SkillFactory
            # 的类目判定同一条规则
            if any(
                fnmatch.fnmatchcase(f"default:{skill_dir.name}", p)
                for p in spec.skills
            ):
                matched.append((skill_dir.name, skill_dir))
            continue
        # 类目目录（无 SKILL.md）只是容器：自己不是 skill（``basic:basic``
        # 匹配 ``basic:*`` 这类自指不走），下钻一层按「类目:名」匹配
        for child in sorted(skill_dir.iterdir()):
            if not child.is_dir() or not (child / "SKILL.md").is_file():
                continue
            if any(
                fnmatch.fnmatchcase(f"{skill_dir.name}:{child.name}", p)
                for p in spec.skills
            ):
                matched.append((child.name, child))
    seen: set[str] = set()
    ordered: list[Path] = []
    for name, path in matched:
        if name in seen:
            continue
        seen.add(name)
        ordered.append(path)
    return ordered


def prepare_session(role: str, run_dir: Path) -> None:
    """把该角色的 skill 面物化进会话工作目录（每次开会话整表重同步）。

    入：``role`` 角色名、``run_dir`` 会话工作目录（claude 的 cwd，项目
    skill 发现点）。出：无。

    同步语义：**目标目录＝该角色此刻该有的集合**——上一角色（或上一码面
    版本）的残留即刻失效删除、本角色集合内容刷新（skill 包跨 run 可变，
    每次重拷代价是毫秒级文件复制）。清场只删**角色物化得出来的名字**
    （全角色可见集的并集）：脊柱物化的监控壳 skill、人手放进去的目录不
    在并集里，重同步碰不着它们——两个写者（角色会话/脊柱起跑面）各清
    各的账，互不越界。未声明 skills 的角色（critic）不物化也不清场——
    它的会话不落在这个目录上，动了反而越界。
    """
    spec = _role_spec(role)
    if not spec.skills:
        return
    target = Path(run_dir).resolve() / ".claude" / "skills"
    try:
        target.mkdir(parents=True, exist_ok=True)
        wanted = {path.name: path for path in skills_for_role(role)}
        # 只清「角色物化得出来」的名字：不在 wanted 又在并集＝上一角色的
        # 残留（角色交替即刻失效）；并集之外的名字不猜来历、一律不动
        owned = {
            path.name
            for other in SESSION_ROLES
            for path in skills_for_role(other)
        }
        for stale in target.iterdir():
            if stale.name in wanted or stale.name not in owned:
                continue
            if stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
        for name, source in wanted.items():
            shutil.copytree(source, target / name, dirs_exist_ok=True)
    except OSError as exc:
        # 失败面＝skill 缺席，不是会话失败：角色说明带着文件路径，真跑时
        # 顶多是少几份参考——告警后让会话照起，不为参考材料拦调起
        _log.warning("skill 物化失败（%s，%s）——会话少 skill 面继续", role, exc)


def materialize_monitor_skill(run_dir: Path) -> None:
    """把脊柱的监控壳 skill（``/tuner``）物化进 run 目录（起跑/resume 时）。

    入：``run_dir`` run 目录。出：无。**幂等、fail-soft、绝不清场**——
    单 skill 内容刷新（``dirs_exist_ok=True``），删除面归角色重同步所有
    （:func:`prepare_session`，且只清角色物化得出来的名字）。

    这是 SB1-4 的装载面：skill 随包分发在包根 ``monitor/`` 类目下，脊柱
    起跑时拷进 ``<run_dir>/.claude/skills/tuner/``——在人面会话（cwd＝
    run 目录的 Claude Code）里即以 ``/tuner`` 可调起；驱动形态 A 下它只
    是监控壳（起跑/状态查询/审批转达/收工报告），不进控制链路。skill
    包缺席时告警放行：监控壳是运维面，缺席不该拦 run 起跑。
    """
    root = _packs_root()
    if root is None:
        _log.warning("skill 包根解析不出——run 目录不装 /tuner 监控壳")
        return
    source = root / _MONITOR_SKILL_CATEGORY / _MONITOR_SKILL_NAME
    if not (source / "SKILL.md").is_file():
        _log.warning("监控壳 skill 缺席（%s）——run 目录不装 /tuner", source)
        return
    target = Path(run_dir).resolve() / ".claude" / "skills" / _MONITOR_SKILL_NAME
    try:
        target.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target, dirs_exist_ok=True)
    except OSError as exc:
        _log.warning("监控壳 skill 物化失败（%s）——run 目录少 /tuner 继续", exc)


def _skills_section(role: str) -> str:
    """出：system prompt 里的「已挂载 skill」一节（路径相对会话 cwd）。"""
    names = [path.name for path in skills_for_role(role)]
    if not names:
        return ""
    lines = [
        "## 已挂载的 skill（物化在本会话工作目录下）",
        "",
        "以下 skill 已物化到本会话工作目录的 `.claude/skills/` 下，可经 Skill 工具"
        "调起；skill 工具不可用时，直接按路径 Read 同一份文件：",
        "",
    ]
    for name in names:
        lines.append(f"- `.claude/skills/{name}/SKILL.md`")
    lines += [
        "",
        "微流程在那份文件里，本说明不复述。两份流程必然漂移，而漂移的那份"
        "一定是没人维护的那份。",
        "",
    ]
    return "\n".join(lines)


def _closing_note_section() -> str:
    """出：system prompt 里的「会话收尾结构化回账」一节。

    字段清单单源取 :data:`im.HANDOFF_NOTE_FIELDS`（与 UPDATE_NOTE 门禁
    同一份判据）——这里再抄一遍就会与校验器漂移，而教歪了的回账会被
    校验器按无回账处理，等于白教。
    """
    example = json.dumps(
        {"handoff_memory": {name: "…" for name in im.HANDOFF_NOTE_FIELDS}},
        ensure_ascii=False,
    )
    fields = "、".join(im.HANDOFF_NOTE_FIELDS)
    return (
        "## 会话收尾：结构化回账（控制面机械解析）\n"
        "\n"
        "回答的最后一段，给一个 ```json 围栏块（多块时只解析最后一块，"
        "围栏外的正文不受影响）：\n"
        "\n"
        f"```json\n{example}\n```\n"
        "\n"
        f"五字段（{fields}）缺一不可、不带未知键；不合 schema 按无回账处理"
        "——不会翻盘你的结论，但下一轮从你的进度接不上。收尾确实无话可说时"
        "可以整节省略。\n"
    )


def system_prompt_text(role: str) -> str:
    """入：``role`` 角色名。出：该角色 claude 会话的 ``--append-system-prompt``
    正文（角色说明 md ＋ skill 路径节 ＋ 收尾回账节；读不到角色说明为空串
    ——空串由调用方跳过旗标，不传空 append）。

    收尾回账节只教给可开会话的角色（analyst/operator）：critic 的输出契约
    是 ``VERDICT``/``REASON`` 两行，由审查提示词自带，教第二套只会互相
    顶掉。
    """
    spec = _role_spec(role)
    blocks: list[str] = []
    base = files("resources") / "configs" / "default"
    for source in spec.prompt_sources:
        try:
            text = base.joinpath(*source.split("/")).read_text(encoding="utf-8")
        except (FileNotFoundError, OSError):
            _log.warning("角色 %s 的说明文件读不到：%s", role, source)
            continue
        if text.strip():
            blocks.append(text.strip())
    if role in SESSION_ROLES:
        skills_block = _skills_section(role)
        if skills_block:
            blocks.append(skills_block)
        blocks.append(_closing_note_section())
    return "\n\n".join(blocks)


def external_mcp_servers(role: str) -> dict[str, dict[str, Any]]:
    """入：``role`` 角色名。出：随该角色会话并进 ``--mcp-config`` 的外部
    stdio MCP 服（已译成 claude 形态；无则为空 dict）。

    来源＝包内 ``config.mcp.json`` 的启用项（旧角色 yml ``mcp:`` patterns
    的迁移面）：仅 stdio、仅启用项；``include/exclude/stateful`` 等 msagent
    框架专属键不迁移。critic 与会话门外的角色一律空——它的证据全在提示词
    里，多一条通道就多一处独立性缺口。
    """
    if role not in SESSION_ROLES:
        return {}
    try:
        raw = json.loads(
            (files("resources") / "configs" / "default" / "config.mcp.json")
            .read_text(encoding="utf-8")
        )
    except (FileNotFoundError, OSError, ValueError):
        _log.warning("外部 MCP 配置读不出——会话只挂脊柱 server")
        return {}
    servers: dict[str, dict[str, Any]] = {}
    for name, cfg in (raw.get("mcpServers") or {}).items():
        if not isinstance(cfg, dict) or not cfg.get("enabled", False):
            continue
        if str(cfg.get("transport") or "stdio") != "stdio":
            continue
        servers[name] = {
            "type": "stdio",
            "command": str(cfg.get("command") or ""),
            "args": list(cfg.get("args") or []),
            "env": dict(cfg.get("env") or {}),
        }
    return servers


def session_argv(role: str) -> list[str]:
    """入：``role`` 角色名。出：该角色会话的 claude 旗标段（argv 追加项）。

    三件套全在此处拼装：``--append-system-prompt``（角色说明）、
    ``--allowedTools``（MCP 服名单＋角色写面）、``--disallowedTools``
    （内置工具的明令禁面）、``--setting-sources project``（**只认会话
    工作目录的项目配置**：把脊柱机器的用户级设置/skill 隔离在外——装配
    面确定性不靠机器上没人维护的 ``~/.claude``）。
    """
    args: list[str] = []
    prompt = system_prompt_text(role)
    if prompt:
        args += ["--append-system-prompt", prompt]
    allowed = list(_ALLOWED_BUILTIN_TOOLS.get(role, ()))
    if role in SESSION_ROLES:
        # 脊柱 MCP 整服放行——真工具门在 session_tools 按角色裁决；
        # critic 不挂 --mcp-config，名单里带一个不存在的服只会误导读者
        allowed.append(f"mcp__{SERVER_NAME}")
    allowed += [f"mcp__{name}" for name in external_mcp_servers(role)]
    if allowed:
        args += ["--allowedTools", ",".join(allowed)]
    denied = _DENIED_BUILTIN_TOOLS.get(role)
    if denied:
        args += ["--disallowedTools", ",".join(denied)]
    args += ["--setting-sources", "project"]
    return args
