#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SUMMARY 门禁（mode=success）：确认 adapt_result.json 真写成了、且自洽。

SUMMARY 是适配子流程里**唯一**写 adapt_result.json 的状态（其他状态只写
`<stage>_verify.json`），所以这里的门禁只核"交付件存在且完整"，不重新判定
适配是否成功——适配质量由 BASE/CALIB/UNPACK/SMOOTH/ROTATE/EP 各自的
`<stage>_verify.json` 说话。

核对项：
1. 观测 status == "ok"，且带 adapt_result_path；
2. adapt_result.json 存在、可解析，status == "ok"；
3. stages 七格齐全（REUSE/BASE/CALIB/UNPACK/SMOOTH/ROTATE/EP），
   每格 status ∈ {ok, skipped, reused}；
4. 顶层契约字段齐全：model_path / model_type / adapter；
   adapter 是对象，带 key / source / code_path / registered，
   source ∈ {builtin, added} 且 registered 为真——与主流程 adapt_ok 同一套判据；
5. evidence{path,sha256} 指向的文件存在且哈希相符。
"""
import hashlib
import json
import os
import sys

STAGES = ["REUSE", "BASE", "CALIB", "UNPACK", "SMOOTH", "ROTATE", "EP"]
ALLOWED_STATUS = {"ok", "skipped", "reused"}


def flow_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve(base, rel):
    """相对路径优先按调用方给的 base（主 run workdir）解析，再退到 flow 根。"""
    if not rel:
        return None
    if os.path.isabs(rel):
        return rel if os.path.exists(rel) else None
    roots = [base, flow_root()]
    if base and not os.path.isabs(base):
        roots.insert(1, os.path.join(flow_root(), base))
    for root in roots:
        if not root:
            continue
        cand = os.path.join(root, rel)
        if os.path.exists(cand):
            return cand
    return None


def main():
    payload = json.load(sys.stdin)
    state = payload.get("state") or {}
    obs = payload.get("observation") or {}
    ctx = state.get("context") or {}
    main_workdir = ctx.get("main_workdir") or state.get("main_workdir")
    workdir = state.get("workdir")

    def reject(reason):
        print(json.dumps({"pass": False, "reason": reason}, ensure_ascii=False))
        return 0

    if obs.get("status") != "ok":
        return reject("summary 未成功：status=%r, state_failure=%r"
                      % (obs.get("status"), obs.get("state_failure")))

    rel = obs.get("adapt_result_path")
    if not rel:
        return reject("观测缺 adapt_result_path（SUMMARY 必须报出交付件位置）")

    path = resolve(main_workdir, rel)
    if not path:
        return reject("adapt_result.json 不存在：%s（main_workdir=%r, workdir=%r）"
                      % (rel, main_workdir, workdir))

    try:
        result = read_json(path)
    except (OSError, json.JSONDecodeError) as exc:
        return reject("adapt_result.json 读不了：%s" % exc)

    if result.get("status") != "ok":
        return reject("adapt_result.status=%r（交付件必须是 ok）" % result.get("status"))

    for key in ("model_path", "model_type"):
        if not result.get(key):
            return reject("adapt_result 缺 %s" % key)

    adapter = result.get("adapter")
    if not isinstance(adapter, dict):
        return reject("adapt_result 缺 adapter 对象（主流程 adapt_ok 只认这个契约）")
    if not adapter.get("key"):
        return reject("adapt_result.adapter 缺 key")
    if adapter.get("source") not in ("builtin", "added"):
        return reject("adapt_result.adapter.source 只能是 builtin/added，收到 %r"
                      % (adapter.get("source"),))
    if not adapter.get("code_path"):
        return reject("adapt_result.adapter 缺 code_path")
    if not adapter.get("registered"):
        return reject("adapt_result.adapter.registered 必须为 true（还没注册到 config.ini）")

    protocols = result.get("protocols")
    if protocols is not None and not isinstance(protocols, list):
        return reject("adapt_result.protocols 必须是数组")

    stages = result.get("stages") or {}
    missing = [s for s in STAGES if s not in stages]
    if missing:
        return reject("adapt_result.stages 缺阶段：%s" % ", ".join(missing))
    bad = ["%s=%r" % (s, stages[s]) for s in STAGES if stages[s] not in ALLOWED_STATUS]
    if bad:
        return reject("adapt_result.stages 取值非法：%s" % ", ".join(bad))

    ev = result.get("evidence") or {}
    ev_path = resolve(main_workdir, ev.get("path"))
    if not ev_path:
        return reject("adapt_result.evidence.path 指向的文件不存在：%r" % ev.get("path"))
    if not ev.get("sha256"):
        return reject("adapt_result.evidence 缺 sha256")
    actual = sha256_file(ev_path)
    if actual != ev.get("sha256"):
        return reject("adapt_result.evidence 哈希不符：记录 %s，实际 %s"
                      % (ev.get("sha256"), actual))

    print(json.dumps({
        "pass": True,
        "reason": "summary ok: %s；adapter=%s(%s)；stages=%s"
                  % (rel, adapter.get("key"), adapter.get("source"),
                     ",".join("%s:%s" % (s, stages[s]) for s in STAGES)),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
