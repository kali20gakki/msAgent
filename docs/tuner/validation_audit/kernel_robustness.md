# Kernel 阶段健壮性整改评审

**最该先改的是失败后的去向。** 现在，一项说明字段不合格可能让六个候选文件都装不上。安装已经完成后，用量核对又可能让 Tuner 拒收。反过来，验收程序自己崩溃却可能降级为成功。这三类问题分别需要修正输入、补做验收、阻止未核实的结果流入下一阶段。

本稿聚焦 42 个影响实验结果或重跑成本的问题，按一次调用的处理次序组织。编号只在本稿内使用，每项包含当前行为、影响、改法、验收示例和对应源码。**P0 建议优先处理丢成果、误交接和重复高成本操作。P1 建议随后处理误拦、诊断和恢复效率。** 优先级是整改建议，实际停机条件另列。

依据为 `tuner-orchestration` 的 `2cc488f4` 与已有实验记录。起点是上一阶段验收完成，终点是准备把控制权交给下一阶段。只看宿主围绕 CC SDK 的调用、收尾和验收。下文的改法和验收示例用于评审，尚未修改代码或重新跑实验。

## 建议先审这五项决定

|建议顺序|要决定的事|建议实施方式|重点条目|
|---|---|---|---|
|1|第一次拒收后，能否保留所有有效成果|原始交付只读归档。重试先确认所缺步骤，单独恢复取件、审查、安装或核账。|B01、E01、E02|
|2|哪些字段允许宿主纠正|宿主填写有权威来源的身份和计量。可选说明单独保存。真实模型、任务、授权或候选冲突仍阻止安装。|B04～B09|
|3|哪些规则要在写插件之前跑完|提前检查实际服务环境、用量核算规则和可测性。用获审候选摘要约束真正写入的文件。|B10、C01～C05、D05、D06、E05|
|4|写入后失败，谁来判断可以继续|记录每台机器的实际版本。缺证明只补验，部分写入先恢复，清理不明暂停交接。|C06～C08、D03、D04|
|5|Kernel 失败后，能否让超参继续|确认全节点原版时可显式跳过。只有验收通过才标采用。证据不全的降级收集不能当作通过。|D07、E03、E04、E08|

如果只安排一次迭代，建议先交付 **原件可恢复、用量在安装前预检、已写未验禁止自动移交**。这三处能直接减少重复优化，并阻止状态不明的插件进入下一轮实验。

## 一次调用怎样走到断点

```text
上一步验收完成
  ↓ A  预算、让渡服务、模型和负载、交接任务书、启动与恢复
  ├─ 发现上次尝试 → 先处理旧安装 C08、旧结果 E01～E02
  ├─ 父进程开始轮询 D02，进程还活着也可能核验进度
  └─ 子进程调用 CC SDK 【会话内部略】
       ↓ B  清理 → 读取正式终态 → 记账和写检查点 → 验结果、提案 → 独立审查
       ↓ C  确定安装目标 → 所有节点先准备 → 逐机替换和读回 → 提交或撤销
       ↓ D  退出判定 → 清理 → 父进程复验结果、安装和用量
       ↓ E  若开启则安排本次后置验证 → 决定重试、阻塞、跳过或移交
  下一角色 / FINAL_BENCH / 收尾
```

这里的安装是替换服务解释器默认导入的 `vllm_ascend` 包中已有的 Python 文件。**提案可读、文件已换、Tuner 已验收、后续进程已加载、实测有收益** 是五个结论。后一项需要额外证据。后置验证是针对本次调用的可选测试，与整条链结束时的 FINAL_BENCH 分开。

## 对照四次历史实验

|实验|最早能确认的关键问题|影响和证据边界|
|---|---|---|
|GLM‑4.5‑Air，cf4b4560-ef7|B05 身份回显唯一差异为插件版本 → E02 隔离使旧路径失效 → E08 转超参|首次未进独立审查和安装。第二次连原结果都没读到。修复版本和修复恢复引用是两项工作。|
|Qwen3‑Next‑80B，20261217151701|D05 无冻结计划却返回用量 → 两次拒收 → E08 转超参|五个文件有提案、无对应安装回执。不能把两次拒收推断成两次安装，也不能反推更早的字段错误。|
|ChatGLM3‑6B，full‑1219|工具记录有服务解释器缺失。11:09:49 转超参，现存回执最后修改时间 12:20:04|相隔约 70 分钟。回执列出的三个文件无法证明切换当时已加载。优先审 C03、D01、D04。|
|GLM4‑9B‑Chat，1219‑r5|工具记录有默认包不可用。15:20:06 转超参，现存回执 15:44:16 写入|相隔约 24 分钟。历史用量在无授权时通过，与本分支常规路径有差异。优先审 C03、D04、D05。|

以上时间取历史记录的 UTC。基线阶段的采样配置冲突和最终复测内部服务登记错误没有计入 Kernel。后文有些例子来自代码可达分支，会明确给出模拟方法，不能理解成这四次都实际遇到过。

## 怎样判断问题有多严重

|现象|对流程的实际影响|评审时看什么|
|---|---|---|
|子进程抛异常或退出码非零|父进程可能恢复、重试、阻塞，也可能凭已有回执改判|保留首次异常、退出报告、原始返回码和实际文件|
|一次任务返回失败|带人工标记时可直接阻塞，否则可能累计失败或触发角色重试|看失败发生在哪一层，不能按报错行数计重试次数|
|安装被拒、被跳过或已回滚|三者都可能表现为没有优化，但现场版本和可恢复步骤不同|看是否进入过写入、回滚结论和每个节点的读回结果|
|已安装而父进程拒收|服务目录可能仍是候选版本|先补验或确认原版，避免直接把未验收文件带入超参|
|收集或后置任务成功|可能复用了旧件、降级收集或根本没测|检查 degraded_collect、skipped_no_candidate 及实机证明|

在支持折叠的 Markdown 预览中，点每项下方的“展开 … 关键源码”即可原地核对。首次评审可以先读每个问题的现象、后果、建议和验收例子，需确认条件时直接看紧随其后的分支。代码保留原文件缩进与原始注释。

## A　进入 Kernel 前，哪些问题会让任务没跑起来或用错输入

|编号|问题|可能后果|建议优先级|
|---|---|---|---|
|A01|预算冻结后，改配置续跑可能直接退出|可能异常退出|P1|
|A02|分配为零、预算不足和主动收尾，日志里都可能像是没跑 Kernel|跳过或收尾|P1|
|A03|上一步的量化成果丢了，Kernel 仍可能使用原模型|静默回退|P1|
|A04|服务停止失败、卡仍忙和探测失败走三条不同路径|可能阻塞整次|P1|
|A05|任务书复用与冻结负载冲突，改 YAML 也未必改变本次输入|派发失败或沿用旧值|P1|
|A06|父进程认可的任务书，子进程可能连续两次按另一套规则检查|启动前后均可拒绝|P1|
|A07|开始计时早于真正启动，启动又早于进程登记|用掉时间或留下失联进程|P1|
|A08|续跑条件不成立，第一次恢复就可能要求人工处理|可能一次阻塞|P1|

### A01　预算冻结后，改配置续跑可能直接退出

**P1 · 可能异常退出**　Tuner 先读冻结计划。旧版与新版账本同时存在且内容不同、计划自身摘要不符都会抛 ValueError。第二版还逐项比轮数与时间配置，并检查角色是否仍可用、计量单位和核验器是否改变。仅用量文件缺失有自动重建路径。

**失败后果**　假如只是为了给 Kernel 多一点时间而直接改已冻结的配置，恢复时也可能失败。异常从规划层传出时，只有 BudgetInsufficient 走预算不足，其他异常可能结束为 `crashed`。这里连 Agent 都还没启动。

**建议改法**　保留计划完整性检查。把“账本损坏”“配置不同”“角色能力缺失”分别报告，列出旧值和新值。恢复默认沿用冻结配置。要追加预算时另存变更记录，沿用已消耗的轮数和时间。

**验收例子**　改动时间配置再恢复，应在派发前看到差异、已用量和可恢复选项。损坏计划不得按全新实验从零计费。

<details>
<summary>展开 A01 关键源码（3 段）</summary>

`src/tuner/round_budget.py` 第 29～40 行
```python
    for old_name, new_name in (("state/round-plan.json", PLAN), ("state/round-usage.json", USAGE)):
        old, new = Path(run_dir) / old_name, Path(run_dir) / new_name
        if old.exists():
            if new.exists() and json.loads(old.read_text(encoding="utf-8")) != json.loads(new.read_text(encoding="utf-8")):
                raise ValueError("conflicting old and new budget state")
            old.replace(new)
    if not path.exists():
        return None
    plan = json.loads(path.read_text(encoding="utf-8"))
    signed = {k: v for k, v in plan.items() if k != "sha256"}
    if plan.get("sha256") != digest(signed):
        raise ValueError("round plan checksum mismatch")
```

`src/tuner/budget.py` 第 46～58 行
```python
    if existing:
        if existing.get("version") != 2:
            return existing
        if existing["config"] != cfg:
            raise ValueError("budget configuration changed after plan freeze")
        for role, allocation in existing["allocations"].items():
            entry = registry.entry_for(role)
            if role not in registry.slots_in_order() or entry is None or allocation["validator"] and (
                    entry.round_protocol, entry.round_unit, entry.round_validator) != (
                    PROTOCOL, allocation["unit"], allocation["validator"]):
                raise ValueError(f"{role}: frozen budget capability unavailable")
        if not (root / USAGE).exists():
            rebuild(root)
```

`src/tuner/coordinator.py` 第 268～274 行
```python
        except Exception as exc:  # noqa: BLE001 - 收口面：任何漏网异常都要落账
            from tuner.budget import BudgetInsufficient
            if isinstance(exc, BudgetInsufficient):
                self._record_stop("budget_insufficient", str(exc))
                return RunOutcome(self.machine.phase, self.machine.round_no, self._ticks_done,
                                  "budget_insufficient", str(exc))
            return self._crashed_outcome(exc)
```

</details>

### A02　分配为零、预算不足和主动收尾，日志里都可能像是没跑 Kernel

**P1 · 跳过或收尾**　轮数按整数分配后可能变成 0。显式跳过、轮数为零或秒数为零都会标 `skipped`。固定时间为正而轮数为零会抛错。时间池先扣已耗时、复测 1200 秒和收尾 600 秒，结果为负才触发这里的 BudgetInsufficient。

**失败后果**　进入阶段决策时还会比剩余可用时间和最低启动窗口。普通路径读角色注册值，第二版计划用 1 秒。时间不足时可直接 `CLOSE`，跳过后继和复测。1 秒只代表允许开始，远不足以证明能够完成优化和安装。

**建议改法**　冻结时展示每个角色的实际轮数、可用秒数和被跳过的具体原因。另为已经产生的结果保留收尾时间，禁止开新轮不应妨碍完成必要的回滚或只读核验。

**验收例子**　分别测试分配 0 轮、时间池为负、已交付后余量不足。应分别看到明确跳过、预算不足和已完成成果的收尾状态。

<details>
<summary>展开 A02 关键源码（4 段）</summary>

`src/tuner/budget.py` 第 77～88 行
```python
    counts = distribute(without_zero(rounds or {}, "exact_rounds"), active, order=roles)
    # Integer rounding can also assign zero business rounds; no role invocation.
    zero_rounds = {s for s, n in counts.items() if n == 0}
    if any(cfg["time"]["exact_minutes"].get(s, 0) > 0 for s in zero_rounds):
        raise ValueError("positive fixed time conflicts with zero allocated business rounds")
    active = tuple(s for s in active if s not in zero_rounds)
    total = cfg["time"]["total_minutes"]
    started = started_epoch if started_epoch is not None else _started(root)
    elapsed = max(0, now - started)
    pool = int(total * 60 - elapsed - MEASUREMENT_RESERVE_S - CLOSING_RESERVE_S) if total is not None else None
    if pool is not None and pool < 0:
        raise BudgetInsufficient(f"budget_insufficient: total={total * 60}s elapsed={elapsed:.0f}s measurement=1200s closing=600s available={pool}s")
```

`src/tuner/budget.py` 第 100～106 行
```python
        allocations[role] = {
            "allocation_id": f"{plan_id}:{role}", "assigned_rounds": counts.get(role, 0),
            "max_s": durations.get(role, 0), "unit": entry.round_unit if supported else f"{role}/unverified",
            "validator": entry.round_validator if supported else None,
            "semantics": "cap", "attempt_limit": None,
            "skipped": role in explicit_zero or counts.get(role) == 0 or durations.get(role) == 0,
        }
```

`src/tuner/coordinator.py` 第 1161～1163 行
```python
        rounds = round_summary(self.run_dir)
        if entry is not None:
            min_window = 1 if self._round_plan() and self._round_plan().get("version") == 2 else int(entry.min_run_window_s)
```

`src/tuner/phases/domain_machine.py` 第 625～635 行
```python
    disposable = inputs.get("remaining_budget_s")
    min_window = inputs.get("min_run_window_s")
    if not dispatch_gate_open(disposable, min_window):
        return pm.Decision(
            target=pm.CLOSE,
            reason=pm.ExitReason.STOP_BUDGET,
            gate_results={"dispatch_gate": False},
            predicate_inputs=inputs,
            detail="可支配余量不足最小可跑窗——收口保终报（预算门高于链位，"
            "脊柱自判：五裁①）",
        )
```

</details>

### A03　上一步的量化成果丢了，Kernel 仍可能使用原模型

**P1 · 静默回退**　量化交付记录中的 `model_path` 指向模型目录。目录、`config.json` 或认可后缀的权重任一缺失，读取函数返回空。随后冻结执行配方时会引用原 baseline/`resolved.json`。

**失败后果**　量化根本没启用、量化明确没有成果、已验收的权重后来丢失，可能得到一样的空值。实验还能继续，但优化对象已经改变。后续性能差异可能被误算成算子收益。

**建议改法**　记录上一步承诺交付的模型与实际绑定的模型。前两种情况可按策略使用原模型。第三种先恢复挂载或交付记录，确需改用原模型时重新确定比较基准。

**验收例子**　量化验收后临时移走权重目录。应看见模型切换原因，不能把原模型成绩记到量化模型名下。

<details>
<summary>展开 A03 关键源码（3 段）</summary>

`src/tuner/delivery.py` 第 354～368 行
```python
def load_base(run_dir: Path | str) -> dict[str, Any] | None:
    """域任务书只绑定目录、配置及权重仍可用的量化模型。"""
    data = read_base_record(run_dir)
    if not data or not data.get("model_path"):
        return None
    path = Path(str(data["model_path"]))
    if not path.is_dir():
        return None
    if not (path / "config.json").is_file():
        return None
    if not any(
        item.is_file() and item.suffix.lower() in _WEIGHT_SUFFIXES
        for item in path.rglob("*")
    ):
        return None
```

`src/tuner/domains/kernel_slot.py` 第 209～211 行
```python
    from tuner.execution import freeze_recipe
    model_base = delivery.load_base(run_dir)
    _, recipe = freeze_recipe(run_dir, resolved, model_base)
```

`src/tuner/execution.py` 第 10～15 行
```python
def freeze_recipe(run_dir, resolved, model=None):
    """Keep original baseline immutable; downstream roles read a stage snapshot."""
    effective = bind_model(resolved, model)
    if model is None:
        return effective, Path(run_dir) / "baseline" / "resolved.json"
    path = Path(run_dir) / "state" / "execution" / (fingerprint(effective) + ".json")
```

</details>

### A04　服务停止失败、卡仍忙和探测失败走三条不同路径

**P1 · 可能阻塞整次**　进入 `YIELD` 时 Tuner 先停自己的原服务。停止异常、普通服务强停后仍活着会令任务失败，转让渡失败。没有实际执行停止也可能是服务本来没在运行。已确认 AISBench 服务释放后，停止其控制进程的部分错误只记告警。

**失败后果**　随后普通卡检查默认每 5 秒探测，最多 60 秒，HBM 占用超过 8192 MB 算忙。明确忙会拒绝交接，通常到 `CONTROL` 阻塞环境。探针坏了或卡的读数为空却可继续，可能随后起服冲突。时间不足可能更早收尾。

**建议改法**　区分已确认空闲、占用、未知。退出后显存回落给有限等待。未知时用服务登记和设备进程交叉核实。不能确认归属就保留工作区，停在交接处，禁止清掉别的实验进程。

**验收例子**　分别模拟延迟释放、外部占卡和探针返回空。第一种可自动继续，第二种禁止抢卡，第三种要记录未核实的节点及卡号。

<details>
<summary>展开 A04 关键源码（7 段）</summary>

`src/tuner/executors/service.py` 第 87～94 行
```python
    aisbench_owned = isinstance(manager, ServiceManager) and manager.deployed_service() is not None
    try:
        acted = manager.stop(timeout_sec=float(params.get("timeout_sec", 30.0)))
    except (OSError, ValueError) as exc:
        return failed(f"服务未全部确认停止：{exc}", ERROR_ENVIRONMENT)
    if not aisbench_owned and manager.is_running():
        return failed("服务在强制终止后仍存活", ERROR_ENVIRONMENT)
    return succeeded(metrics={"stopped": acted})
```

`src/tuner/resources/aisbench_release.py` 第 87～98 行
```python
    atomic_write_json(completed, {'service_id': service['service_id'], 'task_state': current['task_state']})
    try:
        identity = _read(runtime / '.runtime/launch-identity.json')
        if not isinstance(identity, dict) or identity.get('task_id') != task:
            raise ValueError('AISBench runtime nonce belongs to a different task')
        request = runtime / 'tuner-stop-runtime.json'
        atomic_write_json(request, {'task_ref': task, 'nonce': identity['nonce']})
        if _cli(config, deadline, 'stop-runtime', '--request', str(request)).get('runtime_stopped') is not True:
            raise ValueError('AISBench did not confirm runtime stop')
    except (OSError, KeyError, ValueError, subprocess.SubprocessError) as exc:
        logging.getLogger(__name__).warning('AISBench service released; runtime stop failed (%s): %s', runtime, exc)
    return True
```

`src/tuner/executors/domain.py` 第 136～141 行
```python
FREE_CARD_THRESHOLD_MB = 8192

# 卡面交接的有界等待（spawn 三闸②）：上一个服务 release 后 HBM 回落有
# 几十秒延迟；等待只推迟拒绝、不放宽判据（超时仍忙→照旧拒绝）。
CARD_HANDOFF_WAIT_S = 60.0
CARD_HANDOFF_POLL_S = 5.0
```

`src/tuner/executors/domain.py` 第 344～351 行
```python
    for card in cards:
        device = by_id.get(int(card))
        used = device.get("hbm_used_mb") if device else None
        if not isinstance(used, int):
            verdict[int(card)] = None  # 探不出：不猜
        else:
            verdict[int(card)] = used > threshold_mb
    return verdict
```

`src/tuner/executors/domain.py` 第 1108～1126 行
```python
    elif grant_cards:
        verdict, probe_error = wait_cards_free(deps, grant_cards)
        if probe_error is not None:
            busy_note = f"卡忙探针没跑成（{probe_error}）——unverified，警告后继续"
        busy = [card for card, is_busy in verdict.items() if is_busy]
        if busy:
            return failed(
                f"租借卡忙（{busy}，HBM 占用超 {FREE_CARD_THRESHOLD_MB}MB）"
                "——gpus_busy_at_handoff：卡面未清零不交割，域轮跳过"
                "（§3.2 让渡序列的机器面没走完或外部占用）",
                "gpus_busy_at_handoff",
                metrics={
                    "gpus_busy_at_handoff": busy,
                    "hbm_verdict": {str(k): v for k, v in verdict.items()},
                },
            )
        unverified = [c for c, v in verdict.items() if v is None]
        if unverified and not busy_note:
            busy_note = f"卡 {unverified} 探不出忙闲（unverified）——警告后继续"
```

`src/tuner/phases/domain_machine.py` 第 384～391 行
```python
    if state == DOMAIN_YIELD:
        if inputs.get("stop_failed"):
            # 自家 serve 停不掉＝现场问题（外部依赖/僵尸占用），相位层 BLOCKED
            return _decision(
                DOMAIN_CONTROL, DomainReason.YIELD_FAILED, inputs
            )
        if inputs.get("service_stopped"):
            return _decision(DOMAIN_SPAWN, DomainReason.YIELD_DONE, inputs)
```

`src/tuner/phases/domain_machine.py` 第 408～416 行
```python
        if spawn_outcome == "busy":
            # 卡面未清零（gpus_busy_at_handoff）：外部占用不抢——跳过域轮，
            # 相位层 BLOCKED（改好现场 resume --unblock 续走）
            return _decision(
                DOMAIN_CONTROL,
                DomainReason.SPAWN_BUSY_REFUSED,
                inputs,
                gates={"cards_free": False},
            )
```

</details>

### A05　任务书复用与冻结负载冲突，改 YAML 也未必改变本次输入

**P1 · 派发失败或沿用旧值**　同一工作区已有可读对象 `kernel_brief.json` 时直接复用。首次生成时若有 `bench_spec.json`，会比较输入长度 `input_tokens`、输出长度 `output_tokens` 和并发 concurrency，分别对应 isl、osl、conc。任一不同会触发装配错误。

**失败后果**　组装层捕获的 ValueError 变成 `assembly_error`，派发器退回失败，重复发同一输入没有帮助。另一个细节是 perf 存在但不是对象时，判断虽检测到类型错误，生成差异文本仍调用 `frozen_perf.get`，可能抛 AttributeError 越过此处的 ValueError 捕获。

**建议改法**　先校验 perf 类型，再生成差异。明确展示本次使用的是复用件还是新生成件，列出两套负载值。允许恢复同一冻结条件，实际改变测量条件时要分开比较，不能悄悄覆盖。

**验收例子**　分别传 `perf=null`、并发从 8 改 16、同工作区只改 YAML。第一种应准确定位 perf，后两种应明确显示最终采用的值及来源。

<details>
<summary>展开 A05 关键源码（5 段）</summary>

`src/tuner/phases/handlers.py` 第 855～862 行
```python
    macro_cycle = int(inputs.get("macro_cycle") or 0)
    invocation_no = int(inputs.get("slot_invocation_no") or 1)
    workspace = dbrief.kernel_round_dir(run_dir, macro_cycle, invocation_no)
    brief_path = workspace / "kernel_brief.json"
    existing = _json_or_none(brief_path)
    if isinstance(existing, dict):
        _announce_kernel_brief(context, brief_path, macro_cycle, invocation_no)
        return existing
```

`src/tuner/domains/brief.py` 第 690～707 行
```python
        frozen_perf = frozen_spec.get("perf") if isinstance(frozen_spec, dict) else {}
        drifted = [
            f"{key}: spec={frozen_perf.get(key)!r} vs resolved={workload[short]!r}"
            for key, short in (
                ("input_tokens", "isl"),
                ("output_tokens", "osl"),
                ("concurrency", "conc"),
            )
            if not isinstance(frozen_perf, dict)
            or frozen_perf.get(key) != workload[short]
        ]
        if drifted:
            raise ValueError(
                "bench_spec.json 与当前 resolved 的负载形状不一致（"
                + "；".join(drifted)
                + "）——spec 是过期冻结件：e2e_config 变更后须重发车重冻，"
                "不得带双源漂移的量具口径进 brief"
            )
```

`src/tuner/phases/handlers.py` 第 640～644 行
```python
    try:
        if slot == pm.KERNEL_SLOT_KEY:
            brief = _kernel_brief_at_plan(context)
        else:
            brief = _domain_brief(context, entry, None)
```

`src/tuner/phases/handlers.py` 第 659～660 行
```python
    except ValueError as exc:
        params["brief"] = {"assembly_error": str(exc)}
```

`src/tuner/executors/domain.py` 第 820～827 行
```python
    if isinstance(brief, dict) and brief.get("assembly_error"):
        reason = str(brief.get("assembly_error"))
        return failed(
            f"任务书装配失败（生成面 fail-closed，未发车）：{reason}"
            "——按生成面单源补齐 resolved／底座记账后重跑（resume 重派）",
            ERROR_CONTRACT,
            metrics={"assembly_error": reason},
        )
```

</details>

### A06　父进程认可的任务书，子进程可能连续两次按另一套规则检查

**P1 · 启动前后均可拒绝**　父进程先验证 `handoff_brief.json` 的结构，错误摘要最多展示 6 项。入口和启动器随后各执行一次 KernelContext.load。入口加载失败会向标准错误输出原因、退出码为 1，可能还没生成本次 `kernel_exit.json`。

**失败后果**　例如通用规则允许 `resource_grant.port_policy` 为 `listed`，Kernel 本地授权只允许固定字段，不含这个键。另一个差异是有轮次配额时 Kernel 要求任务书版本 1.5，计量单位必须是 `kernel_operator_e2e/v1`，`attempt_limit` 即使为 `null` 也要有键。重发原任务书会稳定复现。

**建议改法**　生成端与消费端共享同一角色规则，父进程在创建子进程前用实际要交付的对象跑一遍 Kernel 检查。跨进程保留输入摘要和真实路径复核。不要让 Agent 修复 Tuner 自己生成的配置。

**验收例子**　对 `listed`、缺 `attempt_limit`、值为 `null` 和错误计量单位做双端对照。父子进程应给出一致结论和精确字段路径。

<details>
<summary>展开 A06 关键源码（7 段）</summary>

`src/tuner/executors/domain.py` 第 839～847 行
```python
    errors = validate_domain_brief(brief, path="handoff_brief.json")
    if errors:
        return failed(
            "brief 不过词表门（生成面 bug——校验器会拒的件就不该派到 spawn；"
            "核对生成面的单源输入后重提）："
            + "；".join(f"{e.field}: {e.message}" for e in errors[:6]),
            ERROR_CONTRACT,
            metrics={"validation_errors": [f"{e.field}: {e.message}" for e in errors]},
        )
```

`src/domain_agents/kernel/kernel_agent_entry.py` 第 183～187 行
```python
        context = KernelContext.load(Path(args.brief), Path(args.run_root))
        return run_attempt(context, lambda resume: _invoke(args, resume), resume=args.resume)
    except Exception as exc:  # noqa: BLE001 - 进程壳：任何失败都转 stderr＋非零退出
        print(f"{ENTRY_NAME}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
```

`src/domain_agents/kernel/launcher.py` 第 43～47 行
```python
    context = KernelContext.load(brief_path, run_root)
    async with execution_progress(context, _attempt_id(context)) as progress:
        return await _invoke_kernel(context=context, brief_path=brief_path, config_path=config_path,
                                    run_dir=run_dir, cleanup=cleanup, review=review, sdk=sdk,
                                    resume=resume, progress_store=progress)
```

`src/tuner/domains/handoff.py` 第 231～236 行
```python
    grant = data["resource_grant"]
    if isinstance(grant, dict) and "port_policy" in grant:
        if grant["port_policy"] not in ("listed", "all"):
            errors.append(FieldError(path, "resource_grant.port_policy", "应为 listed 或 all"))
        if grant["port_policy"] == "all" and data.get("domain") != "hyperparam":
            errors.append(FieldError(path, "resource_grant.port_policy", "all 仅允许用于 hyperparam"))
```

`src/domain_agents/kernel/domain_contract.py` 第 256～259 行
```python
    grant = data["resource_grant"]
    if grant is not None:
        _object(grant, "nodes service_ports ownership release_terms self_test", "lease_window_s", path="resource_grant")
        _nodes(grant["nodes"], "resource_grant.nodes")
```

`src/domain_agents/kernel/domain_contract.py` 第 278～287 行
```python
    if "round_budget" in process:
        if data["schema_version"] != "1.5":
            _fail("schema_version", "round_budget requires brief schema 1.5")
        from domain_agents.common.round_budget import validate_grant
        try:
            validate_grant(process["round_budget"])
            if process["round_budget"]["unit"] != "kernel_operator_e2e/v1" or "attempt_limit" not in process["round_budget"]:
                _fail("process.round_budget", "Kernel requires kernel_operator_e2e/v1 and attempt_limit")
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
```

`src/domain_agents/common/round_budget.py` 第 30～33 行
```python
def validate_grant(value):
    required = {"plan_id", "plan_sha256", "allocation_id", "unit", "assigned_rounds"}
    if not isinstance(value, dict) or not required <= value.keys() or value.keys() - required - {"attempt_limit", "semantics"}:
        raise ValueError("invalid process.round_budget fields")
```

</details>

### A07　开始计时早于真正启动，启动又早于进程登记

**P1 · 用掉时间或留下失联进程**　预算控制先写入开始时间，再写任务书、建目录、起进程。解释器、启动参数或日志目录异常都可能让实际调用没有开始。进程创建成功后，父进程才把 PID 和本次回收标记等写到 `spawn.json`。

**失败后果**　文件系统满或权限变化可能使子进程已在运行而登记缺失。现有防重复逻辑依赖旧记录、监管协议号和 PID。子进程还有执行锁，但父进程仍可能失去轮询与接管依据。确认进程死亡前不应再次拉起。

**建议改法**　启动前持久化调用标识、工作区和准备状态。启动后补 PID，失败时根据回收标记、工作区和进程身份接管或回收。启动耗时和真实调优耗时分开报告，续跑不得无条件重置预算。

**验收例子**　在创建进程后模拟 `spawn.json` 写失败。恢复后只能有一个归属明确的进程，已耗时间可追踪，不能再开一份同一实验。

<details>
<summary>展开 A07 关键源码（4 段）</summary>

`src/tuner/executors/domain.py` 第 783～790 行
```python
        with exclusive_lock(workspace / (".kernel-spawn.lock" if is_kernel else ".domain-spawn.lock")):
            previous = read_spawn_record(workspace) or {}
            pid = previous.get("pid")
            guarded = previous.get("kernel_exit_protocol") == 1 if is_kernel else True
            if guarded and isinstance(pid, int) and _pid_alive(pid):
                # Before the first result exists a duplicate spawn could already
                # erase the live child's PID and its unique REAP mark.
                return succeeded(metrics={"still_running": True, "pid": pid})
```

`src/tuner/executors/domain.py` 第 1129～1137 行
```python
    if budget is not None:
        budget = control(deps.run_dir, slot, start=True)
        brief["process"]["budget_control"] = budget
    if not retry:
        brief_path.write_text(
            json.dumps(brief, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    for sub in ("scratch", "evidence"):
        (workspace / sub).mkdir(parents=True, exist_ok=True)
```

`src/tuner/executors/domain.py` 第 1186～1198 行
```python
        pid, proc = _launch(
            argv,
            env=env,
            cwd=workspace,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
        )
    except OSError as exc:
        return failed(
            f"插件进程起不来（{type(exc).__name__}: {exc}）——argv 首项 "
            f"{argv[0]!r}（核对注册件 invocation 的可执行面）",
            ERROR_SCRIPT,
        )
```

`src/tuner/executors/domain.py` 第 1224～1227 行
```python
    if supervised:
        from domain_agents.kernel.contracts import atomic_json
        record["kernel_exit_protocol"] = 1
        atomic_json(workspace / SPAWN_FILE_NAME, record)
```

</details>

### A08　续跑条件不成立，第一次恢复就可能要求人工处理

**P1 · 可能一次阻塞**　新开时工作区已有状态链或属于另一份任务书会拒绝。续跑却没有状态链、已写出最终交付回执也会拒绝。早期崩溃有例外。同一任务书、原记录 `running` 或 `failed`、无结果及旧调用回执时可尝试从零恢复。

**失败后果**　正常续跑校验不通过会写 `invalid_state`，父进程可直接要求人工处理。此外，重试遇到上次已完成但结果丢失，只有旧回执对应原尝试且状态为 `needs_input` 才允许按补输入特例重开。它和失败退出后的隔离分支不同。

**建议改法**　先确定已有结果属于哪个调用，再明确选择接管活进程、仅补交付、恢复状态或从零启动。已交付时优先补收集。现场相互矛盾时给出冲突文件和缺失字段，不清空工作区。

**验收例子**　用已提交回执再次进入恢复，应只核对交付。若任务书确属另一调用，则阻止复用，原结果仍可读。

<details>
<summary>展开 A08 关键源码（4 段）</summary>

`src/domain_agents/kernel/lifecycle.py` 第 142～151 行
```python
    if not resume:
        if _has_state_chain(context.workspace):
            raise ContractError("kernel state chain already exists; resume the original brief with --resume")
        session = context.workspace / ".kernel-local-session.json"
        if session.exists() and read_json(session).get("brief_sha256") != digest(context.brief):
            raise ContractError("workspace already belongs to a different brief")
    elif not _has_state_chain(context.workspace):
        raise ContractError("no kernel state chain for this brief; start a fresh attempt")
    elif (context.evidence / DELIVERY_RECEIPT).exists():
        raise ContractError("kernel already delivered a final invocation receipt")
```

`src/domain_agents/kernel/lifecycle.py` 第 167～174 行
```python
        if (not resume or not path.is_file() or context.result_path.exists()
                or (context.evidence / "invocation_receipt.json").exists()):
            raise
        previous = read_json(path)
        if (previous.get("brief_sha256") != digest(context.brief)
                or previous.get("state") not in {"running", "failed"}):
            raise
        _validate_attempt(context, resume=False)
```

`src/domain_agents/kernel/lifecycle.py` 第 211～215 行
```python
            report.update(state="failed", reason="invalid_state",
                          message=f"{type(exc).__name__}: {exc}"[:4096], exit_code=1)
            atomic_json(path, report)
            print(f"kernel-agent-entry: {report['message']}", file=sys.stderr)
            return report["exit_code"]
```

`src/tuner/executors/domain.py` 第 1046～1052 行
```python
        if (previous_receipt.get("attempt_id") != previous["reap_mark"]
                or previous_receipt.get("domain_status") != "needs_input"):
            return failed(
                "算子已完成，但工作区缺少已验收的结果。请核对并恢复原算子结果后重新收账",
                ERROR_CONTRACT,
                metrics={"human_required": "已交卷的终态结果不在场——盘上证据要人核对恢复"},
            )
```

</details>

## B　SDK 返回后，哪些校验会挡住整份交付

|编号|问题|可能后果|建议优先级|
|---|---|---|---|
|B01|SDK 已返回，清理异常仍能使结果进不了验收|安装前失败|P0|
|B02|SDK 提示完成，却缺实际交互次数或触发硬截断|拒收或无候选|P1|
|B03|有 kernel_result.json，宿主却找不到正式交付|安装前失败|P1|
|B04|结果多一个说明字段，或把可省字段填成 null，整份被拒|安装前失败|P0|
|B05|GLM‑4.5‑Air 只错一个插件版本，六个文件没进入安装|安装前失败|P0|
|B06|耗时、吞吐或最佳方案说明填错，连源码也无法交付|安装前失败|P1|
|B07|提案可读数为零，真实错误可能藏在说明字段里|安装前失败|P1|
|B08|只交文件增量、多给一个候选，或声明了空快照|安装前失败|P1|
|B09|证据路径、内容摘要和提案引用，失败后没有明确补件入口|安装前失败|P1|
|B10|本地校验、独立审查、父进程复验重复读件，规则还可能不同|安装前或安装后拒绝|P0|

### B01　SDK 已返回，清理异常仍能使结果进不了验收

**P0 · 安装前失败**　宿主先比对调用前后交接任务书的整个对象，再在 finally 中停止自己负责的服务、关闭自己创建的 SDK。任务书被改、清理失败、关闭失败都可使正常返回无法到达写收尾检查点的位置。

**失败后果**　这时工作区可能已有候选和已提交状态，却没有 `launcher-finalization.json`。后续无法直接走只补收尾路径。如果清理和业务同时失败，只看最外层异常还可能误把清理错误当成第一现场。

**建议改法**　拿到 SDK 返回就单独保存原始调用编号、状态、用量和候选引用，标为待清理。保留首个异常和后续清理错误。只有任务归属、输入未改及清理均确认后，才从取件继续。无法证明服务已释放时禁止写插件。

**验收例子**　让 SDK 正常返回，随后令清理超时。候选和用量应能找回，清理结束前安装次数为零，清理恢复后不重新搜索候选。

<details>
<summary>展开 B01 关键源码（2 段）</summary>

`src/domain_agents/kernel/launcher.py` 第 103～114 行
```python
        result = await sdk.run_role("kernel", **kwargs)
        if read_json(brief_path) != context.brief:
            raise ContractError("frozen brief was changed during invocation")
    finally:
        from .progress import finalizing
        with finalizing(progress_store, cleanup is not None):
            try:
                if cleanup is not None:
                    await cleanup(context)
            finally:
                if owned and sdk is not None:
                    await sdk.aclose()
```

`src/domain_agents/kernel/launcher.py` 第 162～173 行
```python
    # Persist successful SDK completion before the fallible review/install phase.
    # The turn ledger can be replayed if an interruption occurs between writes.
    atomic_json(checkpoint_path, {
        "brief_sha256": digest(context.brief), "terminal_sha256": tip.sha256,
        "result_sha256": digest(result_data), "sdk_status": result.status,
        "turns_before": used_turns, "turns_used": total_turns,
        "invocation_id": result.invocation_id, "usage": result.usage,
        "trace_dir": str(getattr(result, "trace_dir", context.evidence)),
        "backend_session_id": getattr(result, "backend_session_id", None),
    })
    record_turns(context.workspace, total_turns)
    await _finish_delivery(context, result_data, total_turns, result.status, review)
```

</details>

### B02　SDK 提示完成，却缺实际交互次数或触发硬截断

**P1 · 拒收或无候选**　SDK 的 status 描述调用是否完成。`kernel_result.json` 的 status 描述优化成果。正常收尾要求 SDK 为 `completed` 且 `usage.num_turns` 是非负整数，缺失、字符串或布尔值都不行。非协作模式还核累计次数。

**失败后果**　现有特例只接受 `error_max_turns` 且约定结果路径不存在。它生成空提案，有轮数授权写 `failed`，无授权写 `exhausted`，直接返回。若已有文件，反而不能走该特例。正常 SDK 返回但用量缺失也会在取正式结果前抛错。

**建议改法**　先保存真实返回和已提交候选，再从可信 SDK 计量记录补数。计量无法核实时标待核账，不把缺失按零计。硬截断时按是否有可信终态区分恢复和无候选，不能仅按文件存在判断。

**验收例子**　分别测试缺 `num_turns`、字符串数值、截断且有草稿、截断且已有终态。均保留原始材料，不将草稿当成有效交付。

<details>
<summary>展开 B02 关键源码（1 段）</summary>

`src/domain_agents/kernel/launcher.py` 第 115～156 行
```python
    turns = result.usage.get("num_turns") if isinstance(result.usage, dict) else None
    valid_turns = type(turns) is int and turns >= 0
    if result.status != "completed":
        if (
            result.error
            and result.error.get("code") == "error_max_turns"
            and not context.result_path.exists()
        ):
            # SDK 硬截断在 Agent 落卷之前——不落账会被 collect 当进程崩溃（B29
            # 真机实锤）。host 侧兜底走契约已有的 exhausted 出口。
            from .delivery import result_object
            max_turns_value = (context.brief["process"].get("budget") or {}).get("max_turns")
            if valid_turns:
                turns_used = used_turns + turns
            elif maximum is not None:
                turns_used = used_turns + maximum
            else:
                turns_used = used_turns
            record_turns(context.workspace, turns_used)
            exhausted = result_object(
                context, status="failed" if context.brief["process"].get("round_budget") else "exhausted",
                detail=f"轮数耗尽（max_turns={max_turns_value}）前未交付任何结构化结果——host 侧兜底落账",
                proposals=[], turns_used=turns_used, runtime="launcher:max_turns_exhausted",
                budget_exhausted=True,
            )
            atomic_json(context.writable(context.result_path), exhausted)
            atomic_json(context.evidence / "invocation_receipt.json", {
                "attempt_id": _attempt_id(context), "domain_status": exhausted["status"],
                "invocation_id": result.invocation_id, "turns_used": turns_used,
                "sdk_status": result.status, "independent_review": None,
                "framework_accepted": False,
            })
            return result
        if valid_turns:
            record_turns(context.workspace, used_turns + turns)
        raise SDKInvocationError(result.status, result.error)
    if not valid_turns:
        raise ContractError("runtime did not provide a valid actual turn count")
    total_turns = used_turns + turns
    if not cooperative and max_turns is not None and total_turns > max_turns:
        record_turns(context.workspace, total_turns)
        raise ContractError("runtime exceeded the turn budget")
```

</details>

### B03　有 kernel_result.json，宿主却找不到正式交付

**P1 · 安装前失败**　宿主从 states/ 取最后一个已提交状态 `committed_tip`，要求它是终态，然后读取其中 `results.kernel_result_ref` 指向的文件。直接写在工作区里的同名结果、聊天文本和未提交草稿均不能替代这条关联。

**失败后果**　草稿已经满足提交条件仍会抛错。草稿不通过时这里只展示前五处问题。终态存在但文件找不到、路径越界或无法解析时也不能安装。此时只让模型再做一次完整调优代价很高。

**建议改法**　把“尚未提交”“终态引用丢失”“文件内容损坏”分开。仅缺提交动作时恢复到提交步骤。原文件丢失时用已知摘要找同一调用的归档。没有可信关联时只补交缺失部分。

**验收例子**　分别留下可提交草稿和一份其他调用的同名文件。前者应能定点续跑，后者必须被拒绝。

<details>
<summary>展开 B03 关键源码（1 段）</summary>

`src/domain_agents/kernel/launcher.py` 第 177～196 行
```python
def _terminal_delivery(context):
    """Read the validated terminal state and its domain result."""
    engine = Engine(context.workspace, context.brief)
    chain = engine.load_chain()
    tip = chain.committed_tip
    if tip is None or tip.state not in TERMINAL:
        detail = ""
        if chain.draft is not None:
            check = engine.check()
            if not check["errors"]:
                detail = f"；draft states/{chain.draft.name} 已可提交"
            else:
                shown = "; ".join(f"{e['field']}: {e['location']}" for e in check["errors"][:5])
                detail = f"；draft states/{chain.draft.name} 校验未过: {shown}"
        raise ContractError(
            f"SDK 调用结束但状态机未达终态（committed tip={tip.name if tip else None}）"
            f"——以 --resume 重入续跑{detail}")
    result_data = read_json(context.writable(
        context.workspace / tip.data["results"]["kernel_result_ref"]))
    return tip, result_data
```

</details>

### B04　结果多一个说明字段，或把可省字段填成 null，整份被拒

**P0 · 安装前失败**　结果顶层必须有 `schema_version`、`brief_id`、status、`identity_echo`、proposals、`claimed_summary`、provenance。可选只有 `status_detail`、`iteration_log`、`private_state`、`round_usage`。版本只认字符串 1.3 或 1.4，携带用量必须 1.4。

**失败后果**　例如模型增加 `notes`，或把 `status_detail` 填成 `null`，均能阻断安装。业务状态也有约束，`completed` 和 `partial` 必须给提案，`exhausted`、`failed`、`needs_input` 必须给空列表。把 `failed` 改为 `partial` 会改变是否允许安装，不能自动猜。

**建议改法**　把非执行类扩展说明隔离保存。明确允许哪些可选空值转成缺省，并给出变更记录。版本未知、关键键疑似拼错、状态与文件矛盾仍要求补交。保留原件，用同一份有版本的规范化结果供审查、安装和父进程复验。

**验收例子**　给合法结果增加一条备注应可继续。把 proposals 拼错、失败状态夹带文件、结果未知版本均不得自动改成可安装。

<details>
<summary>展开 B04 关键源码（3 段）</summary>

`src/domain_agents/kernel/domain_contract.py` 第 60～71 行
```python
def _object(value, required: str, optional: str = "", *, path: str) -> dict:
    if type(value) is not dict:
        _fail(path, "expected object")
    needed = set(required.split())
    allowed = needed | set(optional.split())
    missing = needed - value.keys()
    unknown = value.keys() - allowed
    if missing:
        _fail(path, f"missing required keys: {', '.join(sorted(missing))}")
    if unknown:
        _fail(path, f"unknown keys: {', '.join(sorted(unknown))}")
    return value
```

`src/domain_agents/kernel/domain_contract.py` 第 327～347 行
```python
def validate_result(data: dict) -> None:
    """Validate result shape/status; do not load proposals or private payloads."""
    _document(data, "result")
    _object(data, "schema_version brief_id status identity_echo proposals claimed_summary provenance",
            "status_detail iteration_log private_state round_usage", path="result")
    _enum(data["schema_version"], ("1.3", "1.4"), "schema_version")
    if "round_usage" in data:
        if data["schema_version"] != "1.4":
            _fail("schema_version", "round_usage requires result schema 1.4")
        from domain_agents.common.round_budget import validate_usage
        try:
            validate_usage(data["round_usage"])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
    _str(data["brief_id"], "brief_id")
    _enum(data["status"], ("completed", "partial", "exhausted", "failed", "needs_input"), "status")
    if "status_detail" in data:
        _str(data["status_detail"], "status_detail", empty=True)
    _strings(data["proposals"], "proposals")
    if bool(data["proposals"]) != (data["status"] in ("completed", "partial")):
        _fail("proposals", "inconsistent with status (completed/partial require proposals; negative states forbid them)")
```

`src/domain_agents/kernel/launcher.py` 第 231～236 行
```python
    atomic_json(context.writable(context.result_path), result_data)

    from .artifacts import inspect_output
    check = inspect_output(context, result_data)
    if not check["contract_validated"]:
        raise ContractError(f"invalid domain delivery: {check}")
```

</details>

### B05　GLM‑4.5‑Air 只错一个插件版本，六个文件没进入安装

**P0 · 安装前失败**　`brief_id` 绑定本次任务。身份对象还要整体相等，模型名、框架名、插件版本、节点列表、主机名和有序卡号都参与。`framework_version` 取 `versions.vllm_ascend`。主程序版本 `versions.vllm` 与插件版本有不同含义。`unknown` 也按字面比较。

**失败后果**　Air 第 1952 条事件里，`partial` 交付有一份可读提案、六个文件。期望 `unknown`，实际 0.30.0，恰等于主程序版本。模型、框架、主机和 0 到 7 号卡都一致。唯一错误 `identity_echo differs from brief identity` 让 `contract_validated=false`，所以独立审查和 `install_best` 都没执行。

**建议改法**　由宿主从冻结任务书生成身份，保留 Agent 回显用于诊断。只有已核实同一调用、实际主机与卡映射、插件根及原始摘要，才允许修正回显来源。`unknown` 不能当任意版本通配符。卡序可能影响绑定，禁止简单排序掩盖真实差异。

**验收例子**　复用 Air 返回。确认环境一致后只重做验收。再替换实际服务节点、卡映射或插件根，必须阻止安装并打印期望与实测值。

<details>
<summary>展开 B05 关键源码（4 段）</summary>

`src/domain_agents/kernel/artifacts.py` 第 51～54 行
```python
    if result.get("brief_id") != context.brief["brief_id"]:
        errors.append("brief_id differs from this invocation")
    if result.get("identity_echo") != identity_echo(context):
        errors.append("identity_echo differs from brief identity")
```

`src/domain_agents/kernel/artifacts.py` 第 112～118 行
```python
def identity_echo(context: KernelContext) -> dict:
    identity = context.brief["identity"]
    return {"model_name": identity["model"]["name"],
            "framework_name": identity["framework"]["name"],
            "framework_version": identity["framework"]["versions"]["vllm_ascend"],
            "nodes": [{"host": n["host"], "cards": list(n["cards"])}
                      for n in identity["hardware"]["nodes"]]}
```

`src/domain_agents/kernel/artifacts.py` 第 106～109 行
```python
    return {"structurally_readable": not errors, "contract_validated": not errors,
            "readable_proposal_count": readable_count,
            "framework_accepted": False, "errors": errors, "warnings": warnings,
            "proposals": proposals}
```

`src/domain_agents/kernel/launcher.py` 第 233～236 行
```python
    from .artifacts import inspect_output
    check = inspect_output(context, result_data)
    if not check["contract_validated"]:
        raise ContractError(f"invalid domain delivery: {check}")
```

</details>

### B06　耗时、吞吐或最佳方案说明填错，连源码也无法交付

**P1 · 安装前失败**　`claimed_summary` 必须是对象，空对象可过。填了最佳提案 ID 就要在可读提案中存在。速度、时延等绝对值要求非负有限数。`provenance.timing.wall_clock_s` 和 `turns_used` 必须是非负整数。把吞吐写成带单位的字符串，或耗时写成 12.5，都可能使结果失败。

**失败后果**　同属辅助信息，`iteration_log` 格式合法但日志缺失或 rounds 不是列表，却已有只告警分支。可以借用这条思路区分交付必需信息和仅供展示的信息。仍需分清自报次数与 SDK 实际账单。

**建议改法**　宿主自行填充调用时间和可信计量。不可解析的可选展示项保留原值并标记不可比较。涉及选哪个候选的 ID 冲突仍需澄清，不能静默选择第一个。未经核实的收益不得用于排名或对外报告。

**验收例子**　同一份合法候选仅把吞吐改成带单位文本，应保留提案并标出指标问题。若最佳 ID 指向另一份提案，应停止自动选择。

<details>
<summary>展开 B06 关键源码（4 段）</summary>

`src/domain_agents/kernel/domain_contract.py` 第 355～363 行
```python
    claimed = _object(data["claimed_summary"], "",
                      "best_proposal_id claimed_e2e_delta_pct claimed_vs best_round claimed_latency "
                      "claimed_throughput",
                      path="claimed_summary")
    _optional_strings(claimed, "best_proposal_id claimed_vs", "claimed_summary", nullable=True)
    if claimed.get("claimed_e2e_delta_pct") is not None:
        _num(claimed["claimed_e2e_delta_pct"], "claimed_summary.claimed_e2e_delta_pct")
    if claimed.get("best_round") is not None:
        _int(claimed["best_round"], "claimed_summary.best_round", 1)
```

`src/domain_agents/kernel/domain_contract.py` 第 386～402 行
```python
    if claimed.get("claimed_throughput") is not None:
        throughput = _object(claimed["claimed_throughput"], "",
                             "throughput_qps baseline_throughput_qps measured_vs",
                             path="claimed_summary.claimed_throughput")
        for key in ("throughput_qps", "baseline_throughput_qps"):
            if throughput.get(key) is not None:
                _num(throughput[key], f"claimed_summary.claimed_throughput.{key}", 0)
        _optional_strings(throughput, "measured_vs", "claimed_summary.claimed_throughput",
                          nullable=True)
    provenance = _object(data["provenance"], "agent timing budget_exhausted", path="provenance")
    agent = _object(provenance["agent"], "name version runtime", path="provenance.agent")
    _optional_strings(agent, "name version runtime", "provenance.agent")
    timing = _object(provenance["timing"], "started ended wall_clock_s turns_used", path="provenance.timing")
    _optional_strings(timing, "started ended", "provenance.timing")
    for key in ("wall_clock_s", "turns_used"):
        _int(timing[key], f"provenance.timing.{key}")
    _bool(provenance["budget_exhausted"], "provenance.budget_exhausted")
```

`src/domain_agents/kernel/artifacts.py` 第 81～84 行
```python
    claimed = result.get("claimed_summary")
    best = claimed.get("best_proposal_id") if isinstance(claimed, dict) else None
    if best is not None and best not in ids:
        errors.append("best_proposal_id does not identify a readable proposal")
```

`src/domain_agents/kernel/artifacts.py` 第 91～98 行
```python
    iteration = result.get("iteration_log")
    if iteration:
        try:
            log = read_json(relative_path(context.workspace, iteration))
            if not isinstance(log.get("rounds"), list):
                raise ContractError("iteration rounds must be an array")
        except (ContractError, TypeError) as exc:
            warnings.append(f"iteration history unavailable (non-blocking): {exc}")
```

</details>

### B07　提案可读数为零，真实错误可能藏在说明字段里

**P1 · 安装前失败**　单份提案要求固定键集。即便 files 全对，缺 rationale、priority 从 0 开始、`expected_effect.confidence` 用大写 HIGH、自测布尔值写成字符串，都会影响可读性。自测为真时 protocol 和 observed 必须存在且不是 `null`，但空对象也能过这一层。

**失败后果**　提案加载捕获错误后将原因放在每项 error。外层可能只看见 positive delivery requires at least one readable proposal，误以为候选不存在。这里校验了自测声明的结构，未证明实际运行过测试。

**建议改法**　顶层显示第一条具体字段、原值和期望类型。对可逆的枚举大小写差异做显式映射，展示文字允许补交。自测证据不足写未验证，不能靠补一个空对象把它算作通过。

**验收例子**　让 confidence 和 observed 同时出错。应列出两个可操作的问题，保留原始文件，不能只报“零份可读提案”。

<details>
<summary>展开 B07 关键源码（3 段）</summary>

`src/domain_agents/kernel/domain_contract.py` 第 405～415 行
```python
def validate_proposal(data: dict) -> None:
    """Validate a single proposal, not cross-proposal uniqueness or application."""
    _document(data, "proposal")
    _object(data, "id priority title kind change rationale evidence_refs expected_effect internal_validation reversible artifacts",
            path="proposal")
    _optional_strings(data, "id title rationale", "proposal")
    _int(data["priority"], "proposal.priority", 1)
    _enum(data["kind"], ("config_snapshot", "serving_flags", "env", "files"), "proposal.kind")
    change = _object(data["change"], "serving_flags env files", path="proposal.change")
    for key in ("serving_flags", "env"):
        _map(change[key], f"proposal.change.{key}")
```

`src/domain_agents/kernel/domain_contract.py` 第 431～448 行
```python
    effect = _object(data["expected_effect"], "metric delta_pct confidence conditions", path="proposal.expected_effect")
    _str(effect["metric"], "proposal.expected_effect.metric")
    _num(effect["delta_pct"], "proposal.expected_effect.delta_pct")
    _enum(effect["confidence"], ("high", "medium", "low"), "proposal.expected_effect.confidence")
    _str(effect["conditions"], "proposal.expected_effect.conditions", empty=True)
    iv = _object(data["internal_validation"], "self_tested", "protocol observed", path="proposal.internal_validation")
    _bool(iv["self_tested"], "proposal.internal_validation.self_tested")
    for key in ("protocol", "observed"):
        value = iv.get(key)
        path = f"proposal.internal_validation.{key}"
        if value is None:
            if iv["self_tested"]:
                _fail(path, "required non-null when self_tested=true")
        elif type(value) not in (str, int, float, dict):
            _fail(path, "expected null, string, finite number or object (not bool)")
        elif type(value) in (int, float):
            _num(value, path)
    _bool(data["reversible"], "proposal.reversible")
```

`src/domain_agents/kernel/artifacts.py` 第 73～80 行
```python
                entry.update(readable=True, kind=proposal["kind"])
            except (ContractError, TypeError) as exc:
                entry["error"] = str(exc)
            proposals.append(entry)
    positive = result.get("status") in {"completed", "partial"}
    readable_count = sum(p["readable"] for p in proposals)
    if positive and not readable_count:
        errors.append("positive delivery requires at least one readable proposal")
```

</details>

### B08　只交文件增量、多给一个候选，或声明了空快照

**P1 · 安装前失败**　提案自身允许 `serving_flags`、env、files、`config_snapshot` 四类。真实授权调优的正向结果却必须恰好一份可加载的 `config_snapshot`。change 同时要有起服参数表、环境表和文件列表，三项至少一项非空。

**失败后果**　只看单份格式，kind=files 可能合格。到整批判定就会失败。提交两份并标了最佳 ID 也不行。相反，只改环境、没有文件的合法快照可能正常通过，但不会替换 vLLM-Ascend 源码。

**建议改法**　从同一已验证候选和冻结基线导出完整快照。只有能够证明缺失部分确实沿用基线才允许补齐。多候选时保留全部，明确确认唯一获审方案再发布。安装状态独立报告文件项数及未安装原因。

**验收例子**　测试仅 files、两个同级候选、只有环境变化三种情况。不得任取第一份，不能把零文件交付显示为插件已更新。

<details>
<summary>展开 B08 关键源码（4 段）</summary>

`src/domain_agents/kernel/domain_contract.py` 第 412～415 行
```python
    _enum(data["kind"], ("config_snapshot", "serving_flags", "env", "files"), "proposal.kind")
    change = _object(data["change"], "serving_flags env files", path="proposal.change")
    for key in ("serving_flags", "env"):
        _map(change[key], f"proposal.change.{key}")
```

`src/domain_agents/kernel/domain_contract.py` 第 424～428 行
```python
    if data["kind"] == "config_snapshot":
        if not any(change.values()):
            _fail("proposal.change", "config_snapshot must contain at least one nonempty face")
    elif not change[data["kind"]]:
        _fail(f"proposal.change.{data['kind']}", "declared change face must not be empty")
```

`src/domain_agents/kernel/artifacts.py` 第 87～90 行
```python
    if context.brief["resource_grant"] is not None and positive:
        if (len(proposals) != 1 or not proposals[0]["readable"]
                or proposals[0].get("kind") != "config_snapshot"):
            errors.append("leased positive delivery requires exactly one loadable config_snapshot")
```

`src/tuner/domains/verify.py` 第 103～141 行
```python
    proposals = result.get("proposals")
    if not isinstance(proposals, list):
        return  # 形态缺失由 schema 步点名
    workspace = Path(
        str(((brief.get("process") or {}).get("workspace_dir")) or "")
    )
    good, rejected = load_result_proposals(workspace, result)
    if len(proposals) != 1 or len(good) != 1 or rejected:
        detail = ""
        if rejected:
            detail = "（不可解析支：" + "；".join(
                f"{r.get('path')!r}: {'；'.join(r.get('errors') or [])[:120]}"
                for r in rejected[:3]
            ) + "）"
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                "租借型交付单元＝快照不拆支（开放点五）：恰一支、"
                "kind=config_snapshot（完整生效面）、产物件可解析"
                f"{detail}——脊柱对整体起服→pair→golden 终审，不拆增量逐支测"
                "（拆支浪费插件的组合判断，「不组合」规则对租借型失配）",
            )
        )
        return
    pd_delta = (
        good[0].get("kind") == "pd_parameter_delta"
        and brief.get("domain") == "hyperparam"
        and (((brief.get("baseline_reference") or {}).get("launch") or {}).get("multi_node") or {}).get("mechanism") == "pd_disaggregated"
    )
    if good[0].get("kind") != "config_snapshot" and not pd_delta:
        errors.append(
            FieldError(
                _RESULT_PATH,
                "proposals",
                f"租借型交付单元须 kind=config_snapshot（完整生效面），"
                f"实际为 {good[0].get('kind')!r}——开放点五：快照不拆支",
            )
        )
```

</details>

### B09　证据路径、内容摘要和提案引用，失败后没有明确补件入口

**P1 · 安装前失败**　提案路径以工作区为根。artifacts 要按证据目录定位实际文件，`evidence_refs` 只是一组说明或引用。文件 path 即使带内嵌 content 也要受路径限制。sha256 须为 64 位小写十六进制，内嵌内容以 UTF-8 字节核验。

**失败后果**　没有 content 时，候选字节可能等安装器打开文件才发现丢失或被改。换行变化也会造成摘要不同。报告只说提案不可读，会把越界、缺附件和内容被篡改混成一类。

**建议改法**　审查前固定提案及全部候选字节，区分必要与补充证据。缺文件从同调用归档按摘要恢复。拒绝越界和摘要不符，禁止根据当前文件重算后直接改写声明值。

**验收例子**　丢一份可恢复的证据时仅补件。候选内容变动一个字节、符号链接逃出工作区时必须零写入。

<details>
<summary>展开 B09 关键源码（4 段）</summary>

`src/domain_agents/kernel/artifacts.py` 第 13～18 行
```python
def relative_path(root: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise ContractError("artifact reference must be a nonempty relative path")
    if ".." in value.replace("\\", "/").split("/"):
        raise ContractError("artifact reference must not traverse parent directories")
    return contained(root, value)
```

`src/domain_agents/kernel/artifacts.py` 第 57～76 行
```python
    if isinstance(refs, list):
        for ref in refs:
            entry = {"path": ref, "readable": False}
            try:
                proposal = read_json(relative_path(context.workspace, ref))
                validate_proposal(proposal)
                if proposal["id"] in ids or proposal["priority"] in priorities:
                    raise ContractError("duplicate proposal id or priority")
                for file in proposal["change"]["files"]:
                    relative_path(context.workspace, file["path"])
                    if "content" in file and hashlib.sha256(file["content"].encode("utf-8")).hexdigest() != file["sha256"]:
                        raise ContractError(f"content sha256 mismatch: {file['path']}")
                for artifact in proposal["artifacts"]:
                    resolve_artifact(context.evidence, artifact)
                ids.add(proposal["id"])
                priorities.add(proposal["priority"])
                entry.update(readable=True, kind=proposal["kind"])
            except (ContractError, TypeError) as exc:
                entry["error"] = str(exc)
            proposals.append(entry)
```

`src/domain_agents/kernel/domain_contract.py` 第 416～423 行
```python
    for index, entry in enumerate(_list(change["files"], "proposal.change.files")):
        path = f"proposal.change.files[{index}]"
        _object(entry, "path sha256", "content", path=path)
        _str(entry["path"], path + ".path")
        if type(entry["sha256"]) is not str or re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]) is None:
            _fail(path + ".sha256", "expected 64 lowercase hexadecimal characters")
        if "content" in entry:
            _str(entry["content"], path + ".content", empty=True)
```

`src/domain_agents/kernel/runtime_install.py` 第 179～183 行
```python
        data = (entry['content'].encode() if 'content' in entry else
                relative_path(context.workspace, entry['path']).read_bytes())
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ContractError('delivered runtime file hash differs from proposal')
        files[name] = {'data': base64.b64encode(data).decode(), 'sha256': entry['sha256']}
```

</details>

### B10　本地校验、独立审查、父进程复验重复读件，规则还可能不同

**P0 · 安装前或安装后拒绝**　启动器对正向交付要求审查回调返回对象且 `verdict=approve`。内置审查执行 Tuner 通用校验，最多回报十项错误。父进程随后又从磁盘验一次。同一份提案在审查、决定有无文件、组装安装任务时会重读。

**失败后果**　多次读用于防止交付被改，但各阶段没有一直携带同一个已审提案摘要。若审查后文件改变，可能发生“审查的是甲，安装时读到乙”。安装回执记录的是安装时读取的提案摘要。这里是代码路径风险，未据此认定历史实验发生过替换。

**建议改法**　把任务书、规范化结果、提案、候选文件清单和各自摘要绑定成一次审查记录。安装前核对已批准摘要，父进程再独立复核真实文件。共用字段规则，保留不同时间点的完整性检查。

**验收例子**　在审查通过与安装开始之间替换提案，并同时更新提案内候选摘要。仍应发现与获审版本不一致，禁止写入。

<details>
<summary>展开 B10 关键源码（5 段）</summary>

`src/domain_agents/kernel/launcher.py` 第 239～251 行
```python
    if result_data["status"] in {"completed", "partial"}:
        if review is None:
            raise ContractError("positive delivery requires an independent review callback")
        # Only the delivery/evidence goes to the reviewer, never the model transcript.
        review_result = await review(context, result_data, check)
        if not isinstance(review_result, dict) or review_result.get("verdict") != "approve":
            raise ContractError(f"independent review did not approve delivery: {review_result}")
        from .runtime_install import install_best
        install_receipt = install_best(context, result_data, completion={
            "attempt_id": _attempt_id(context), "turns_used": total_turns,
            "sdk_status": sdk_status,
            "result_sha256": digest(result_data),
            "independent_review": review_result})
```

`src/domain_agents/kernel/kernel_agent_entry.py` 第 61～71 行
```python
    from tuner.domains.verify import verify_domain_result

    errors = verify_domain_result(brief, result)
    if errors:
        return {
            "verdict": "reject",
            "errors": [
                f"{error.path}.{error.field}: {error.message}" for error in errors[:10]
            ],
        }
    return {"verdict": "approve", "reviewer": "spine-verify"}
```

`src/tuner/executors/domain.py` 第 2073～2099 行
```python
    errors = verify_domain_result(brief, result)
    if errors:
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_CONTRACT,
            error=(
                "回账件验账不过（整份拒收）："
                + "；".join(f"{e.field}: {e.message}" for e in errors[:6])
            ),
            agent_status=result.get("status")
            if isinstance(result.get("status"), str)
            else None,
        )
        return failed(
            "回账件验账不过（§3 ①-④，整份拒收——半可信的回账比没有回账危险）；"
            "域代理按 validation_errors 逐条修齐后重提："
            + "；".join(f"{e.field}: {e.message}" for e in errors[:6]),
            ERROR_CONTRACT,
            metrics={
                "validation_errors": [f"{e.field}: {e.message}" for e in errors],
                "reaped_pids": reaped,
                "pid": pid,
            },
        )
```

`src/domain_agents/kernel/runtime_install.py` 第 194～203 行
```python
def install_best(context, result, *, rpc=None, completion=None):
    """Publish a validated positive delivery to every default install, or undo it."""
    if not context.brief.get('resource_grant') or result.get('status') not in {'partial','completed'}:
        return None
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    entries = proposal['change']['files']
    if not entries:
        return None
    proposal, jobs, files = _jobs(context, result)
```

`src/domain_agents/kernel/runtime_install.py` 第 165～170 行
```python
def _jobs(context, result):
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    baseline = read_json(context.evidence / 'workflow/runtime-baseline.json')
    if baseline['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime installation baseline differs from this brief')
```

</details>

## C　安装 vLLM-Ascend，哪些错误会留下不确定的文件状态

|编号|问题|可能后果|建议优先级|
|---|---|---|---|
|C01|通过独立审查却没有进入安装，或缺原始快照才失败|跳过安装或安装前失败|P0|
|C02|候选文件有内容，安装器仍无法确定写到哪里|安装前失败|P1|
|C03|跑了几小时才发现服务 Python 看不到 vllm_ascend|安装准备失败|P0|
|C04|节点和卡顺序不同、环境覆盖或授权不一致|安装前失败|P1|
|C05|任一节点原版变化、语法错误或备份冲突，会拦住整批|整批拒绝或回滚|P1|
|C06|远端写入超时，控制端无法仅凭返回码判断是否已改文件|可能部分写入|P0|
|C07|最后一份回执写失败也可能回滚，强杀又可能根本来不及回滚|回滚或现场不明|P0|
|C08|安装已完成，补回执却仍依赖原结果、提案和调用凭据|可恢复或直接阻塞|P0|

### C01　通过独立审查却没有进入安装，或缺原始快照才失败

**P0 · 跳过安装或安装前失败**　安装器先看资源授权和业务状态。正常授权的 `completed` 或 `partial` 才可能写入。它读唯一提案的 `change.files`，空列表直接返回。启动器仍可生成 `framework_accepted`=`true`，`runtime_install`=`not_required`。

**失败后果**　有文件时要读 `runtime-baseline.json`，核对任务书摘要，再为每个节点查原始包目录和每份文件的旧摘要。只要某台缺一项就可能在创建安装回执前失败。原始快照只能说明安装前的文件状态。

**建议改法**　返回明确原因，区分没有候选、只有参数改动、声明有代码却没交文件、缺原版快照。按节点和文件列出缺失项。丢失原版凭据时只能从可信记录恢复，禁止把可能已改过的目录补认成原版。

**验收例子**　只改参数的交付应显示未请求写文件。两个节点少一个原始摘要时要显示具体节点和路径，两个节点均保持原版。

<details>
<summary>展开 C01 关键源码（4 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 194～203 行
```python
def install_best(context, result, *, rpc=None, completion=None):
    """Publish a validated positive delivery to every default install, or undo it."""
    if not context.brief.get('resource_grant') or result.get('status') not in {'partial','completed'}:
        return None
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    entries = proposal['change']['files']
    if not entries:
        return None
    proposal, jobs, files = _jobs(context, result)
```

`src/domain_agents/kernel/runtime_install.py` 第 165～171 行
```python
def _jobs(context, result):
    from .artifacts import relative_path
    proposal = read_json(relative_path(context.workspace, result['proposals'][0]))
    baseline = read_json(context.evidence / 'workflow/runtime-baseline.json')
    if baseline['brief_sha256'] != digest(context.brief):
        raise ContractError('runtime installation baseline differs from this brief')
    files = {}
```

`src/domain_agents/kernel/runtime_install.py` 第 185～191 行
```python
    for node in _plan(context):
        original = baseline['nodes'][node['id']]
        request = {'files': {n: {**f, 'baseline_sha256': original['files'][n]} for n,f in files.items()},
                   'root': original['root'], 'token': digest(context.brief)[:16],
                   'backup': str(PurePosixPath(node['workspace']) / 'kernel-install-backups' / digest(context.brief))}
        jobs.append((node, request))
    return proposal, jobs, files
```

`src/domain_agents/kernel/launcher.py` 第 253～266 行
```python
    atomic_json(context.evidence / DELIVERY_RECEIPT, {
        "schema_version": "1.0",
        "brief_sha256": digest(context.brief),
        "result_sha256": digest(result_data),
        "attempt_id": attempts,
        "sdk_status": sdk_status,
        "framework_accepted": True,
        "domain_status": result_data.get("status"),
        "runtime_install": (
            "installed" if isinstance(install_receipt, dict)
            and install_receipt.get("state") == "installed"
            else "not_required"
        ),
    })
```

</details>

### C02　候选文件有内容，安装器仍无法确定写到哪里

**P1 · 安装前失败**　从完整路径中第一个 `vllm_ascend` 段起截取目标。候选目录不同但截取后目标相同会报重复。包名缺失、扩展名不是 .py、目标不存在、真实路径不在默认包内都不能写。内嵌 content 优先，否则从工作区读取字节。

**失败后果**　例如 ops/`linear.py` 缺包名前缀，或两个试验目录都指向 `vllm_ascend/ops/linear.py`，前面能读提案仍可能在这里失败。现有安装只替换默认包内已有 Python 文件，不能新增模块或发布二进制包。

**建议改法**　交付前生成候选路径、包内目标、旧摘要、新摘要对照清单。路径无歧义时由宿主生成，不猜测裸文件名。新增文件和不支持的类型应尽早提示，保留可另行发布的成果。

**验收例子**　同时交两份同名目标、一个新增文件、一个合格文件。应一次列出全部冲突，在有明确完整方案前不做部分安装。

<details>
<summary>展开 C02 关键源码（3 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 129～133 行
```python
def _name(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or path.suffix != '.py' or path.parts[0] != 'vllm_ascend':
        raise ContractError('runtime files must be relative vllm_ascend/*.py source paths')
    return path.as_posix()
```

`src/domain_agents/kernel/runtime_install.py` 第 172～183 行
```python
    for entry in proposal['change']['files']:
        parts = PurePosixPath(entry['path']).parts
        if 'vllm_ascend' not in parts:
            raise ContractError('runtime install needs an explicit vllm_ascend source path')
        name = _name('/'.join(parts[parts.index('vllm_ascend'):]))
        if name in files:
            raise ContractError('duplicate runtime install destination')
        data = (entry['content'].encode() if 'content' in entry else
                relative_path(context.workspace, entry['path']).read_bytes())
        if hashlib.sha256(data).hexdigest() != entry['sha256']:
            raise ContractError('delivered runtime file hash differs from proposal')
        files[name] = {'data': base64.b64encode(data).decode(), 'sha256': entry['sha256']}
```

`src/domain_agents/kernel/runtime_install.py` 第 27～35 行
```python
paths={}
for name in q['files']:
 p=(root.parent/name).resolve()
 if not p.is_relative_to(root) or p.suffix!='.py' or not p.is_file():
  raise RuntimeError('only existing Python files inside default vllm_ascend are supported: '+name)
 paths[name]=p
if q['action']=='capture':
 print(json.dumps({'root':str(root),'files':{n:sha(p) for n,p in paths.items()}}));sys.exit()
if str(root)!=q['root']:raise RuntimeError('default package import root changed')
```

</details>

### C03　跑了几小时才发现服务 Python 看不到 vllm_ascend

**P0 · 安装准备失败**　无显式部署时依次找 `aisbench_env.python`、`cli_runtime.python`、当前解释器。取到第一个非空配置就返回。显式部署按节点取 `serving_python` 或 python。最终在对应主机及可能的容器内用 `find_spec` 找默认包，再取入口文件的真实父目录。

**失败后果**　GLM4‑9B r5 曾报 `default vllm_ascend import is unavailable`。ChatGLM3 曾出现 `missing serving_python`。两条信息所处调用点可能不同，不能把历史故障都归因于字段缺失。随便换一个能导入的 Python 也可能把优化写到服务根本不用的包。

**建议改法**　启动 SDK 前在真实服务环境做只读预检，冻结主机、容器、解释器、包目录和可写条件。安装前重看目录及摘要。若环境异常只修环境、重做预检和安装，不重新搜索算子。

**验收例子**　让控制环境能导入、服务容器不能导入。必须在昂贵调优前暴露。修复后要求安装器与服务进程报告同一插件根。

<details>
<summary>展开 C03 关键源码（4 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 68～79 行
```python
def _serving_python(config):
    """Resolve the local serving environment from the recorded recipe."""
    environment = config.get('environment') if isinstance(config, dict) else None
    profiles = environment.get('profiles') if isinstance(environment, dict) else None
    if isinstance(profiles, dict):
        for name in ('aisbench_env', 'cli_runtime'):
            profile = profiles.get(name)
            if isinstance(profile, dict):
                python = profile.get('python')
                if isinstance(python, str) and python.strip():
                    return python
    return sys.executable
```

`src/domain_agents/kernel/runtime_install.py` 第 99～103 行
```python
        if node['id'] not in used:
            continue
        if config.get('deployment') is None:
            node = {**node, 'serving_python': serving_python}
        targets.append(node)
```

`src/domain_agents/kernel/runtime_install.py` 第 118～126 行
```python
def _rpc(context, node, request):
    from domain_agents.common.model_service.manager import host_command, run
    code = 'import base64;exec(base64.b64decode(' + repr(base64.b64encode(WORKER.encode()).decode()) + '))'
    command = [node.get('serving_python') or node['python'], '-B', '-c', code]
    container = node.get('container')
    if container:
        command = ['docker', 'exec', '-i', container.get('id') or container['name'], *command]
    output = run(host_command(node, command), payload=json.dumps(request), timeout=60)
    return json.loads(output)
```

`src/domain_agents/kernel/runtime_install.py` 第 21～26 行
```python
q=json.load(sys.stdin)
spec=importlib.util.find_spec('vllm_ascend')
if spec is None or not spec.origin: raise RuntimeError('default vllm_ascend import is unavailable')
root=Path(spec.origin).resolve().parent
backup=Path(q['backup'])
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
```

</details>

### C04　节点和卡顺序不同、环境覆盖或授权不一致

**P1 · 安装前失败**　安装时重新打开 `recipe_ref`。显式部署要重新校验，单机用首个授权主机和租期合成计划。部署推导出的节点、卡列表与授权逐项比较，包括顺序。只负责 router 的节点排除。没有实际模型服务节点就拒绝。

**失败后果**　合并节点和服务的环境变量后，非路由服务若配置了非空 `PYTHONPATH` 就拒绝。原因是即使改了默认包，服务也可能优先加载另一个副本。此处重新比较的是节点和卡，不能代替后置验证的端口检查。

**建议改法**　将部署解析与访问预检前移。仅对确认无顺序语义的字段做规范化。涉及卡映射、服务实例、容器或导入目录的差异，先证明一致，无法确认时保留候选并暂停发布。

**验收例子**　调换物理卡绑定或让服务设置自定义 `PYTHONPATH`，应在启动前说明具体冲突。纯路由节点不应被要求安装插件。

<details>
<summary>展开 C04 关键源码（2 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 84～105 行
```python
    config = read_json(Path(context.brief['baseline_reference']['launch']['recipe_ref']))
    grant = context.brief['resource_grant']
    serving_python = _serving_python(config)
    if config.get('deployment') is None:
        plan = from_resolved(config, host=grant['nodes'][0]['host'],
                             workspace=str(context.scratch / 'model-service'),
                             lease_seconds=grant['lease_window_s'])
    else:
        plan = validate_plan(config['deployment'])
    nodes, _ = resources(plan)
    if nodes != grant['nodes']:
        raise ContractError('runtime install deployment differs from granted nodes/cards')
    used = {s['node'] for s in plan['services'] if s['role'] != 'router'}
    targets = []
    for node in plan['nodes']:
        if node['id'] not in used:
            continue
        if config.get('deployment') is None:
            node = {**node, 'serving_python': serving_python}
        targets.append(node)
    if not targets:
        raise ContractError('runtime installation requires a model service target')
```

`src/domain_agents/kernel/runtime_install.py` 第 108～115 行
```python
    for service in plan['services']:
        if service['role'] == 'router':
            continue
        node = next(n for n in targets if n['id'] == service['node'])
        env = {**node.get('env', {}), **service.get('env', {})}
        if env.get('PYTHONPATH'):
            raise ContractError('frozen model service uses PYTHONPATH; default-source promotion is ambiguous')
    return targets
```

</details>

### C05　任一节点原版变化、语法错误或备份冲突，会拦住整批

**P1 · 整批拒绝或回滚**　现有实现先给所有目标执行 prepare，再发第一条 install。每台检查真实根、原文件摘要、候选字节摘要和 Python 编译。备份存在必须与原版一致。写入与撤销前还会查备份，实机只接受原版或本次候选。

**失败后果**　第二台准备失败时第一台可能已有备份，但尚未收到正式替换命令。已经能 compile 也只证明语法通过。并发实验若同时改同一路径，第三种内容会被拒绝覆盖。这些保护直接关系到原环境能否恢复。

**建议改法**　保留整批预检和摘要检查，返回节点、失败文件、预期值及实测值。把无副作用的检查尽量一次跑全，备份按任务隔离。给同一服务包的发布操作加互斥，避免独立工作区撞到同一目录。

**验收例子**　最后一台准备时引入语法错误，验证前面所有节点正式文件零变化。注入其他实验的修改，不能强行安装或覆盖回滚。

<details>
<summary>展开 C05 关键源码（2 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 223～226 行
```python
    try:
        # Preflight/backup every target before modifying any target.
        for node, req in jobs:
            call(node, {**req, 'action': 'prepare'})
```

`src/domain_agents/kernel/runtime_install.py` 第 36～51 行
```python
if q['action']=='prepare':
 for n,p in paths.items():
  if sha(p)!=q['files'][n]['baseline_sha256']:raise RuntimeError('installed source changed: '+n)
  data=base64.b64decode(q['files'][n]['data'],validate=True)
  if hashlib.sha256(data).hexdigest()!=q['files'][n]['sha256']:raise RuntimeError('patch hash mismatch')
  compile(data,str(p),'exec')
 backup.mkdir(parents=True,exist_ok=True)
 for n,p in paths.items():
  dest=backup/n;dest.parent.mkdir(parents=True,exist_ok=True)
  if dest.exists() and sha(dest)!=q['files'][n]['baseline_sha256']:raise RuntimeError('backup conflict')
  if not dest.exists():dest.write_bytes(p.read_bytes())
elif q['action'] in ('install','rollback'):
 for n,p in paths.items():
  f=q['files'][n]; original=backup/n
  if sha(original)!=f['baseline_sha256']:raise RuntimeError('backup hash mismatch')
  if sha(p) not in (f['baseline_sha256'],f['sha256']):raise RuntimeError('concurrent source change: '+n)
```

</details>

### C06　远端写入超时，控制端无法仅凭返回码判断是否已改文件

**P0 · 可能部分写入**　每台先把节点 ID 写入 `writing_nodes`，再放入内存撤销列表，最后发 install。返回的 root 和完整 files 摘要表一致才登记 nodes。远端调用超时 60 秒。写入使用同目录临时文件、同步、复制权限、替换，随后删旧字节码并回读。

**失败后果**　原子替换的范围是一个文件。节点上多个文件、不同节点之间仍可能一半新一半旧。删除缓存失败、回传丢失或回执写失败时，实际文件可能已经变了。`writing_nodes` 只能证明发起过或准备发起写入。

**建议改法**　先确认远端写入已结束，按节点重新读取实际文件，分为全原版、全候选、混合、第三种内容和不可达。未确认前禁止再次并发安装。全候选仍须核验调用与审查凭据。混合先撤销，未知暂停。

**验收例子**　模拟第二台替换后断开连接。不能按连接失败推断该台没写。恢复须给出每台每个文件的实际版本，不能重复启动两个写入者。

<details>
<summary>展开 C06 关键源码（3 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 121～126 行
```python
    command = [node.get('serving_python') or node['python'], '-B', '-c', code]
    container = node.get('container')
    if container:
        command = ['docker', 'exec', '-i', container.get('id') or container['name'], *command]
    output = run(host_command(node, command), payload=json.dumps(request), timeout=60)
    return json.loads(output)
```

`src/domain_agents/kernel/runtime_install.py` 第 227～237 行
```python
        for node, req in jobs:
            receipt['writing_nodes'].append(node['id'])
            atomic_json(path, receipt)  # Persist intent before an unknown transport outcome.
            installed.append((node, req))  # Include unknown transport outcomes in undo.
            observed = call(node, {**req, 'action': 'install'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed runtime fingerprint mismatch')
            receipt['nodes'][node['id']] = observed
            atomic_json(path, receipt)
        receipt['state'] = 'installed'
        atomic_json(path, receipt)
```

`src/domain_agents/kernel/runtime_install.py` 第 52～64 行
```python
 for n,p in paths.items():
  f=q['files'][n]
  data=(backup/n).read_bytes() if q['action']=='rollback' else base64.b64decode(f['data'],validate=True)
  if hashlib.sha256(data).hexdigest()!=(f['baseline_sha256'] if q['action']=='rollback' else f['sha256']):
   raise RuntimeError('write content hash mismatch')
  tmp=p.with_name(p.name+'.msagent-'+q['token']+'.tmp')
  with tmp.open('wb') as stream:stream.write(data);stream.flush();os.fsync(stream.fileno())
  os.chmod(tmp,p.stat().st_mode);os.replace(tmp,p)
  # Timestamp-based Python bytecode can otherwise reuse a same-size old file.
  cache=p.parent/'__pycache__'
  for cached in cache.glob(p.stem+'.*.pyc'):cached.unlink()
else:raise RuntimeError('unknown runtime installation action')
print(json.dumps({'root':str(root),'files':{n:sha(p) for n,p in paths.items()},'backup':str(backup)}))
```

</details>

### C07　最后一份回执写失败也可能回滚，强杀又可能根本来不及回滚

**P0 · 回滚或现场不明**　节点都写完后才提交 `installed`。这个写入仍在 try 内，普通异常会对可能写过的节点逆序撤销。每台要重新核对原始根和文件摘要。没有撤销错误记 `rolled_back`，有任意失败记 `rollback_failed`，原始故障和撤销错误分别保存。

**失败后果**　prepare 失败时撤销列表可以为空，也会出现 `rolled_back`。强杀、断电或连错误回执都写不进去时可能留下 `preparing`。恢复会按 `writing_nodes` 判断哪些机器要撤销，其他机器只读核验。清单不可信时拒绝自动恢复。

**建议改法**　保留自动撤销。额外展示“未写入即失败”“已写后恢复原版”“仍有差异”的分机结果。先恢复到确认一致的状态，再允许切换角色。回滚失败的节点不得只记日志后继续。

**验收例子**　分别模拟节点准备失败、写 `installed` 回执失败、备份损坏、进程强杀。前两者应可确认原版，后两者必须有可追踪的恢复入口或人工待办。

<details>
<summary>展开 C07 关键源码（2 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 234～250 行
```python
            receipt['nodes'][node['id']] = observed
            atomic_json(path, receipt)
        receipt['state'] = 'installed'
        atomic_json(path, receipt)
    except Exception as exc:
        errors = {}
        for node, req in reversed(installed):
            try:
                restored = call(node, {**req, 'action': 'rollback'})
                if restored['root'] != req['root'] or restored['files'] != {n:f['baseline_sha256'] for n,f in req['files'].items()}:
                    raise ContractError('rollback fingerprint mismatch')
            except Exception as undo:
                errors[node['id']] = str(undo)
        receipt.update(state='rollback_failed' if errors else 'rolled_back', error=str(exc), rollback_errors=errors)
        atomic_json(path, receipt)
        raise ContractError(f'runtime promotion failed; inspect {path}: {exc}; rollback={errors}') from exc
    return receipt
```

`src/domain_agents/kernel/runtime_install.py` 第 292～307 行
```python
    writing = saved.get('writing_nodes')
    if not isinstance(writing, list) or any(n not in {node['id'] for node, _ in jobs} for n in writing):
        raise ContractError('interrupted installation has no reliable write intent')
    errors = {}
    for node, req in reversed(jobs):
        try:
            observed = call(node, {**req, 'action': 'rollback' if node['id'] in writing else 'capture'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['baseline_sha256'] for n,f in req['files'].items()}:
                raise ContractError('interrupted installation baseline mismatch')
        except Exception as exc:
            errors[node['id']] = str(exc)
    saved.update(state='rollback_failed' if errors else 'rolled_back', rollback_errors=errors)
    atomic_json(path, saved)
    if errors:
        raise ContractError(f'interrupted runtime installation rollback failed: {errors}')
    return None
```

</details>

### C08　安装已完成，补回执却仍依赖原结果、提案和调用凭据

**P0 · 可恢复或直接阻塞**　父进程重试、启动入口或异常退出观察都可能尝试恢复。`installed` 与 `preparing` 都要重读原结果、提案、原始快照并重建安装任务。任务书、结果、提案三个摘要都要匹配。回滚失败或未知状态禁止自动接管。

**失败后果**　已安装还要求成功调用凭据 completion，必要时兼容旧 `invocation_receipt.json`，核对 SDK 状态、尝试 ID 和结果摘要，再逐节点采集文件。通过可以免重跑。缺少候选原件甚至可能在准备撤销前就失败。父进程重试时能直接设置 `kernel_install_recovery_pending`。

**建议改法**　发布前持久化恢复所需清单和经审核的候选原件，连同回滚依据独立保存。只缺正式交付回执时，验证实际环境后补回执。不能仅凭旧的 `installed` 字样宣布成功。

**验收例子**　装完后删除正式交付回执，应可只补收尾。再删除提案工作副本，仍能从受核验归档恢复。摘要对不上必须停在现场核查。

<details>
<summary>展开 C08 关键源码（3 段）</summary>

`src/domain_agents/kernel/runtime_install.py` 第 258～273 行
```python
    path = context.evidence / 'workflow/runtime-install.json'
    if not path.exists():
        return None
    saved = read_json(path)
    if saved.get('state') == 'rolled_back':
        return None
    if saved.get('state') == 'rollback_failed':
        raise ContractError('runtime rollback failed; automatic checkpoint restore is blocked')
    if saved.get('state') not in {'installed', 'preparing'}:
        raise ContractError('unknown runtime installation state')
    result = read_json(context.result_path)
    proposal, jobs, files = _jobs(context, result)
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal)}
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ContractError('runtime installation record differs from frozen delivery')
```

`src/domain_agents/kernel/runtime_install.py` 第 275～291 行
```python
    if saved['state'] == 'installed':
        completion = saved.get('completion')
        # Old installed records can only be recovered with their existing final receipt.
        final = context.evidence / 'invocation_receipt.json'
        if completion is None and final.is_file():
            completion = read_json(final)
        if (not isinstance(completion, dict) or completion.get('result_sha256') != digest(result)
                or completion.get('sdk_status') != 'completed'
                or not completion.get('attempt_id')
                or attempt_id is not None and completion['attempt_id'] != attempt_id):
            raise ContractError('installed delivery lacks a matching successful invocation')
        for node, req in jobs:
            observed = call(node, {**req, 'action': 'capture'})
            if observed['root'] != req['root'] or observed['files'] != {n:f['sha256'] for n,f in files.items()}:
                raise ContractError('installed delivery was modified; checkpoint restore is blocked')
        atomic_json(final, completion)
        return completion
```

`src/tuner/executors/domain.py` 第 960～969 行
```python
        try:
            kernel_context = KernelContext.load(brief_path, Path(deps.run_dir))
            with exclusive_lock(workspace / ".kernel-attempt.lock"):
                recovered = recover_install(kernel_context, attempt_id=previous.get("reap_mark"))
            if recovered is not None:
                return succeeded(metrics={"already_finished": True, "result_path": str(result_path),
                                           "gate": "runtime_install_recovery"})
        except (ValueError, OSError, KeyError) as exc:
            return failed(f"Kernel 安装恢复失败：{exc}", ERROR_CONTRACT,
                          metrics={"human_required": "kernel_install_recovery_pending"})
```

</details>

## D　Tuner 收集时，哪些情况会拒收已装文件或漏掉必要检查

|编号|问题|可能后果|建议优先级|
|---|---|---|---|
|D01|退出码为 1 却显示 succeeded，可能掩盖收尾错误|可能误判成功|P1|
|D02|进程还活着，轮次进度核对已经可以报任务失败|收集任务提前失败|P1|
|D03|清理未确认，重试资格会被人工阻塞覆盖|可能一次阻塞|P0|
|D04|安装完成后，Tuner 还要按本次提案、节点和实机再次验收|已写入后拒收|P0|
|D05|Qwen 的 round_usage 字段合法，父进程却两次拒收|已写入后也可拒收|P0|
|D06|有授权仍会因轮数、停止原因、时钟或目录写法被拒|已写入后也可拒收|P0|
|D07|正常报校验错会被拒，验收器自己抛异常反而可能成功|可能漏验|P0|

### D01　退出码为 1 却显示 succeeded，可能掩盖收尾错误

**P1 · 可能误判成功**　子进程原本失败时，如果存在符合本次调用的正式交付凭据，会把 `exit_code` 改为 0，原值留在 `observed_returncode`。正式凭据检查启动器接收标志、SDK 状态、尝试 ID、任务书和结果摘要。旧式回执的兼容判据较少。

**失败后果**　这能避免提交完成后因为收尾中断而重跑。代价是最终成功标记可能掩盖原始退出原因。ChatGLM3、GLM4‑9B 和 Qwen 记录都出现过成功状态与 `observed_returncode`=1 并存。凭这两个字段无法确定当时安装是否成功。

**建议改法**　保留免重跑能力，同时保留原始异常、信号、采用的回执版本和改判依据。单列进程退出、交付接受、插件安装及实机验收，禁止把其中任一项扩展成其余三项。

**验收例子**　模拟安装提交后进程异常退出。可恢复已提交结果，原错误仍可查。若回执属于另一尝试，不得据此改判。

<details>
<summary>展开 D01 关键源码（3 段）</summary>

`src/domain_agents/kernel/lifecycle.py` 第 223～232 行
```python
            if received:
                _signal_failure(report, received[0])
            if report["state"] == "failed" and _delivery_committed(context, report["attempt_id"]):
                report.update(state="succeeded", reason=None, message="", signal=None,
                              observed_returncode=report["exit_code"], exit_code=0)
            _round(context, report)
            atomic_json(path, report)
        if report["state"] == "failed":
            print(f"kernel-agent-entry: {report['message']}", file=sys.stderr)
        return report["exit_code"]
```

`src/domain_agents/kernel/lifecycle.py` 第 259～276 行
```python
    if isinstance(receipt, dict):
        return (
            receipt.get("framework_accepted") is True
            and receipt.get("sdk_status") == "completed"
            and receipt.get("attempt_id") == attempt_id
            and receipt.get("brief_sha256") == digest(context.brief)
            and receipt.get("result_sha256") == digest(result)
        )
    try:
        legacy = read_json(context.evidence / "invocation_receipt.json")
    except ContractError:
        return False
    if "result_sha256" in legacy:
        # 旧式回执：attempt_id 与逐字节结果哈希双重绑定。
        return (legacy.get("attempt_id") == attempt_id
                and legacy["result_sha256"] == digest(result))
    # 状态机 deliver 回执只是提交事实，不证明 launcher review/install 已成功。
    return False
```

`src/domain_agents/kernel/lifecycle.py` 第 287～302 行
```python
    try:
        context = KernelContext.load(brief_path, run_root)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        report = _report({}, pid, attempt_id)
        report.update(state="failed", reason="invalid_brief", message=str(exc), exit_code=returncode)
        return report
    report = _report(context.brief, pid, attempt_id)
    try:
        saved = read_json(context.writable(context.workspace / REPORT_NAME))
    except ContractError:
        saved = {}
    matched = (saved.get("version") == 1 and saved.get("pid") == pid
            and saved.get("brief_id") == report["brief_id"] and saved.get("run_id") == report["run_id"]
            and (attempt_id is None or saved.get("attempt_id") == attempt_id))
    if matched and saved.get("state") == "succeeded" and returncode in {None, 0} and not oom_killed:
        return saved
```

</details>

### D02　进程还活着，轮次进度核对已经可以报任务失败

**P1 · 收集任务提前失败**　有 `process.round_budget` 时，收集器会刷新进度。该动作发生在确认进程最终交付之前。部分重算异常已有 `verification_error` 记录，但继续抛出的 ValueError、OSError 或 KeyError 会变成 `validation_errors`，使这次收集失败。

**失败后果**　短暂读不到正在更新的文件与配额真的不一致，会在上层出现相似的错误。写出结果也不表示子进程已退。正常仍在运行时可见 `still_running`，预算截止观察值也不等于进程退出证明。

**建议改法**　进程活着且只遇到暂时读盘异常时，保留上一次可信进度，有限重读。授权冲突立即暂停新动作并核对原任务。只有终态再做最终计量，进度采集失败不应消耗新一轮优化机会。

**验收例子**　在更新进度时制造一次读盘失败。恢复后仍收集原 PID。换成另一 `allocation_id` 时则应阻止继续记账。

<details>
<summary>展开 D02 关键源码（3 段）</summary>

`src/tuner/executors/domain.py` 第 1835～1842 行
```python
    if brief.get("process", {}).get("round_budget"):
        from tuner.round_budget import refresh_usage
        try:
            refresh_usage(deps.run_dir, brief, terminal_reason=(
                "execution_failed" if not alive and not result_path.is_file() else None))
        except (ValueError, OSError, KeyError) as exc:
            return failed(f"轮次进度核验失败：{exc}——核对冻结配额与检查点后重提", ERROR_CONTRACT,
                          metrics={"validation_errors": [str(exc)]})
```

`src/tuner/round_budget.py` 第 141～159 行
```python
    plan = read_plan(run_dir)
    if plan is None:
        return None
    slot = brief["domain"]
    if plan.get("version") == 2 and not plan["allocations"][slot]["validator"]:
        record_usage(run_dir, slot, {"completed_rounds": None, "verified": False})
        return None
    if brief["process"].get("round_budget") != grant(run_dir, slot):
        raise ValueError("progress brief differs from frozen allocation")
    module, name = plan["allocations"][slot]["validator"].split(":")
    try:
        value = validate_usage(getattr(importlib.import_module(module), name)(brief, Path(run_dir), None))
        expected = grant(run_dir, slot)
        if (value["allocation_id"], value["assigned_rounds"]) != (expected["allocation_id"], expected["assigned_rounds"]):
            raise ValueError("progress adapter returned a different allocation")
    except (ValueError, OSError, KeyError) as exc:
        # Never turn unverifiable state into a claimed completed round.
        value = {"completed_rounds": None if plan.get("version") == 2 else 0, "quota_status": "unfulfilled" if terminal_reason else "pending",
                 "shortfall_reason": terminal_reason, "verification_error": str(exc)}
```

`src/tuner/executors/domain.py` 第 1979～1992 行
```python
    return succeeded(
        metrics={
            "still_running": True,
            "pid": pid,
            "result_path": str(result_path),
            "lease_remaining_s": (
                max(0.0, deadline_epoch - time.time())
                if deadline_epoch is not None
                else None
            ),
            "budget_exceeded": time.time() >= (budget_control.get("deadline_epoch") or float("inf")) if budget_control else False,
            "budget_observation_only": True,
        }
    )
```

</details>

### D03　清理未确认，重试资格会被人工阻塞覆盖

**P0 · 可能一次阻塞**　开启后置验证时，进程退出后先清服务。清理失败带 `post_run_cleanup_pending`，仍有同标记活进程则先返回 `cleaning_up` 等待。普通失败退出另查服务清理，失败会设置 `kernel_service_cleanup_pending`。

**失败后果**　即使之前是临时网关故障、原本允许重试，也可能因清理失败停住。此时重发 Kernel 既不能修复服务归属，还可能让旧服务与新服务争卡。要保留原始失败和阻塞交接的第二个原因。

**建议改法**　把服务清理做成可单独恢复的动作。列出未释放服务 ID、节点、标记、归属证据与最后一次探测。只清理已确认属于本实验的资源。完成后继续原收集或触发原定重试。

**验收例子**　先制造一次可重试错误，再令服务释放接口超时。可单独补清理，用户能同时看到两条错误，不能在旧服务仍在时启动新的优化。

<details>
<summary>展开 D03 关键源码（3 段）</summary>

`src/tuner/executors/domain.py` 第 1789～1798 行
```python
    if verify and not alive:
        cleanup_error = _cleanup_model_services(brief, deps.run_dir)
        if cleanup_error is not None:
            cleanup_error.metrics["human_required"] = "post_run_cleanup_pending"
            return cleanup_error
        mark = str(record.get("reap_mark") or "")
        reap_by_mark(mark)
        if any((_proc_environ(child) or {}).get(ENV_REAP_MARK) == mark and _pid_alive(child)
               for child in _reap_candidate_pids()):
            return succeeded(metrics={"still_running": True, "pid": pid, "cleaning_up": True})
```

`src/tuner/executors/domain.py` 第 1870～1873 行
```python
            cleanup_receipt = _stop_domain_services(brief, deps.run_dir)
            cleanup_pending = cleanup_receipt is not None and not cleanup_receipt["stopped"]
            if cleanup_pending:
                human_required = "kernel_service_cleanup_pending"
```

`src/tuner/executors/domain.py` 第 1328～1336 行
```python
def _cleanup_model_services(brief, run_dir):
    receipt = _stop_domain_services(brief, run_dir)
    if receipt is not None and not receipt.get("stopped"):
        return failed(
            f"{brief['domain']} 服务未确认释放：{receipt.get('error')}",
            ERROR_ENVIRONMENT,
            metrics={"human_required": "kernel_service_cleanup_pending"} if brief["domain"] == "kernel" else {},
        )
    return None
```

</details>

### D04　安装完成后，Tuner 还要按本次提案、节点和实机再次验收

**P0 · 已写入后拒收**　父进程按注册表取专用核验器。Kernel 只对正向且有文件的提案查安装。`runtime-install.json` 必须存在且为 `installed`，任务书、结果、提案三个对象摘要必须一致。节点集合必须完全匹配，节点备份路径须是字符串。实际插件根、实机摘要、回执里的摘要都要与候选对齐。

**失败后果**　这一步能拦截“只有提案没安装”。也可能因安装后仅改了一段说明、临时连不上目标机、回执丢失而拒收。这里只执行只读核验和错误返回，不会自动执行安装器里的撤销。磁盘上可能仍是新版。

**建议改法**　保留逐机校验。将“暂时无法核实”“实机确实不一致”“说明元数据发生变化”分别处理。前者只重试采集，第二种隔离现场，第三种比对获审原件并按版本规则重验，不能直接忽略摘要差异。

**验收例子**　分别在安装后中断一次连接、修改一个目标文件、改写结果备注。前者应允许免安装补验，其他两种需要能定位是哪份对象变化。

<details>
<summary>展开 D04 关键源码（4 段）</summary>

`src/tuner/executors/domain.py` 第 1998～2004 行
```python
    validator = builtin_registry().result_validator_for(brief.get("domain"))
    if validator is None:
        return None, None
    try:
        return None, validator(brief, result, Path(deps.run_dir))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return str(exc), None
```

`src/domain_agents/kernel/runtime_install.py` 第 347～358 行
```python
def validate_delivery(brief, result, run_root):
    """Require installed runtime patches for positive Kernel deliveries."""
    if result.get("status") not in {"completed", "partial"} or not result.get("proposals"):
        return
    from .artifacts import relative_path
    from .context import KernelContext

    context = KernelContext.from_brief(brief, run_root)
    for ref in result["proposals"]:
        proposal = read_json(relative_path(context.workspace, ref))
        if (proposal.get("change") or {}).get("files"):
            verify_installed(context, result, proposal)
```

`src/domain_agents/kernel/runtime_install.py` 第 310～321 行
```python
def verify_installed(context, result, proposal):
    """Read-only verification of an installed runtime receipt and live files."""
    path = context.evidence / 'workflow/runtime-install.json'
    if not path.is_file():
        raise ContractError(
            'kernel delivery has file changes but workflow/runtime-install.json is missing'
        )
    saved = read_json(path)
    expected = {'brief_sha256': digest(context.brief), 'result_sha256': digest(result),
                'proposal_sha256': digest(proposal), 'state': 'installed'}
    if any(saved.get(k) != v for k, v in expected.items()):
        raise ContractError('runtime installation receipt does not match the frozen delivery')
```

`src/domain_agents/kernel/runtime_install.py` 第 331～344 行
```python
    targets = _plan(context)
    nodes = saved.get('nodes')
    if not isinstance(nodes, dict) or set(nodes) != {n['id'] for n in targets}:
        raise ContractError('installation receipt does not cover the deployment')
    for node in targets:
        saved_node = nodes[node['id']]
        if not isinstance(saved_node, dict) or not isinstance(saved_node.get('backup'), str):
            raise ContractError('runtime installation receipt node is incomplete')
        observed = _rpc(context, node, {'action': 'capture', 'files': files,
                                        'backup': saved_node['backup']})
        if (observed.get('root') != saved_node.get('root')
                or observed.get('files') != files or saved_node.get('files') != files):
            raise ContractError('installed candidate fingerprint changed')
    return saved
```

</details>

### D05　Qwen 的 round_usage 字段合法，父进程却两次拒收

**P0 · 已写入后也可拒收**　结果版本 1.4 可以携带用量。结构检查只回答这个对象是否合法，父进程另问“我到底有没有给这次调用分配轮数”。第二版若有未跳过的分配却无正式授权，可检查声明后记为未核验。其余无对应授权时，结果出现 `round_usage`，或任务书 process 里有 `round_budget` 键，都会被拒。即使只填空值也不能解决是否有键的问题。

**失败后果**　Qwen3‑Next 第 528、534 条事件均为 `round usage without a frozen plan`，第 536 条仍转超参。现场有五个文件提案和原始快照，缺对应安装回执。能确认的是用量拒收，更早 `domain_contract` 的精确失败字段无法还原。当前分支的正常路径先复验安装再验用量，历史记录不能证明这五个文件当时已写入。

**Qwen 当时的用量声明**　下面六项能通过结构校验。allocation_id 是自报配额名，assigned_rounds 为空表示未设固定轮数，completed_rounds 是业务完成数。最后三项说明已经结束、候选耗尽、证据在 states/。这些内容无法替代 Tuner 下发授权。

```json
{
  "allocation_id": "kernel-c0-r1",
  "assigned_rounds": null,
  "completed_rounds": 5,
  "quota_status": "finished",
  "shortfall_reason": "candidates_exhausted",
  "state_ref": "states/"
}
```

**建议改法**　把“应否有用量”放到安装前。仅在冻结计划、交接任务书和历史记录共同证明从未授权时，由宿主把多余声明另存为备注，生成不含用量的审查副本。计划丢失或授权冲突时必须先找回原账。复验与记账拆开，预检不写账。

**验收例子**　用上述历史值模拟无授权、有授权、计划被误删。第一种保留声明且不入账，第二种正常核验，第三种要求恢复计划。任何一次重试都不能重复扣轮数。

<details>
<summary>展开 D05 关键源码（4 段）</summary>

`src/domain_agents/kernel/domain_contract.py` 第 332～340 行
```python
    _enum(data["schema_version"], ("1.3", "1.4"), "schema_version")
    if "round_usage" in data:
        if data["schema_version"] != "1.4":
            _fail("schema_version", "round_usage requires result schema 1.4")
        from domain_agents.common.round_budget import validate_usage
        try:
            validate_usage(data["round_usage"])
        except ValueError as exc:
            raise ContractError(str(exc)) from exc
```

`src/domain_agents/common/round_budget.py` 第 47～67 行
```python
def validate_usage(value):
    required = {"allocation_id", "assigned_rounds", "completed_rounds", "quota_status",
                "shortfall_reason", "state_ref"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError("invalid round_usage fields")
    for key in ("allocation_id", "state_ref"):
        if not isinstance(value[key], str) or not value[key].strip():
            raise ValueError(f"round_usage.{key} must be nonempty")
    if value["quota_status"] in {"running", "finished"}:
        assigned = value["assigned_rounds"]
        if assigned is not None:
            positive_int(assigned, "assigned_rounds")
        completed = positive_int(value["completed_rounds"], "completed_rounds", 0)
        if assigned is not None and completed > assigned:
            raise ValueError("completed_rounds exceeds allocation")
        reason = value["shortfall_reason"]
        if reason is not None and reason not in SHORTFALL_REASONS | {"max_rounds"}:
            raise ValueError("invalid stop reason")
        if (value["quota_status"] == "finished") != (reason is not None):
            raise ValueError("finished usage requires a stop reason; running usage must not have one")
        return value
```

`src/tuner/round_budget.py` 第 83～99 行
```python
def verify_usage(run_dir, brief, result):
    expected = grant(run_dir, brief["domain"])
    if expected is None:
        plan = read_plan(run_dir)
        allocation = (plan.get("allocations") or {}).get(brief["domain"]) if plan is not None else None
        if allocation is not None and plan.get("version") == 2 and not allocation.get("skipped"):
            claimed = result.get("round_usage")
            if claimed is not None:
                value = validate_usage(claimed)
                if (value["allocation_id"], value["assigned_rounds"]) != (
                        allocation["allocation_id"], allocation["assigned_rounds"]):
                    raise ValueError("result allocation mismatch")
            record_usage(run_dir, brief["domain"], {"completed_rounds": None, "verified": False})
            return None
        if "round_usage" in result or "round_budget" in brief["process"]:
            raise ValueError("round usage without a frozen plan")
        return None
```

`src/tuner/executors/domain.py` 第 2101～2131 行
```python
    delivery_error, workload = _delivery_validation(brief, result, deps)
    if delivery_error:
        message = (
            "领域交付校验失败："
            f"{delivery_error}"
        )
        _log_runtime(
            deps.run_dir, slot, phase="failed",
            workspace=_rel(deps, result_path.parent),
            result_name=result_path.name,
            attempt=int(record.get("spawn_attempt") or 1),
            error_class=ERROR_CONTRACT,
            error=message,
            agent_status=result.get("status")
            if isinstance(result.get("status"), str)
            else None,
        )
        return failed(
            message,
            ERROR_CONTRACT,
            metrics={"validation_errors": [delivery_error]},
        )

    from tuner.round_budget import verify_usage, record_usage
    try:
        usage = verify_usage(deps.run_dir, brief, result)
        if usage is not None:
            record_usage(deps.run_dir, brief["domain"], usage)
    except (ValueError, OSError, KeyError) as exc:
        return failed(f"round budget verification failed: {exc}——核对原配额、检查点和引用证据，修复 round_usage 后重提，勿重置计数", ERROR_CONTRACT,
                      metrics={"validation_errors": [str(exc)]})
```

</details>

### D06　有授权仍会因轮数、停止原因、时钟或目录写法被拒

**P0 · 已写入后也可拒收**　第二版先比原始预算时钟，再比整份配额和 `brief_id`。上限模式最终要 `finished` 并填原因。`needs_input` 对应同名原因，`failed` 对应 `execution_failed`，`partial_delivery` 仅支持 Kernel 的 `partial`。固定轮数未满时还有更窄的原因集合。

**失败后果**　`state_ref` 要精确等于 states/，少末尾斜杠也会失败。目录必须存在。声称 `time_exhausted` 时距离原截止点不能还超过 900 秒。最终重算完整用量并整体比较，不能拿 SDK 交互数填已完成的算子轮数。

**建议改法**　由宿主根据原分配、持久化状态和可信时钟生成计量字段。确认相同工作区真实目录后，可统一 states 与 states/ 的表示。轮数矛盾、时间证据不足或停止原因冲突时只补验，不推测原因，不提前写插件。

**验收例子**　检查末尾斜杠差异、超报一轮、离截止还有两小时却报耗尽。只允许修正表示差异，后两种必须给出实际数值和证据差异。

<details>
<summary>展开 D06 关键源码（3 段）</summary>

`src/tuner/round_budget.py` 第 100～132 行
```python
    plan = read_plan(run_dir)
    if plan.get("version") == 2:
        from tuner.budget import control
        if brief["process"].get("budget_control") != control(run_dir, brief["domain"]):
            raise ValueError("budget clock differs from the original invocation")
    if brief["process"].get("round_budget") != expected or result.get("brief_id") != brief["brief_id"]:
        raise ValueError("round allocation or invocation identity mismatch")
    value = validate_usage(result.get("round_usage"))
    if value["shortfall_reason"] == "partial_delivery" and not (
            brief.get("domain") == "kernel" and result.get("status") == "partial"):
        raise ValueError("partial_delivery is only valid for a Kernel partial result")
    if expected.get("semantics") == "cap":
        if value["quota_status"] != "finished" or not value["shortfall_reason"]:
            raise ValueError("final cap result requires finished usage and a stop reason")
        reason = value["shortfall_reason"]
        if (result.get("status") == "needs_input" and reason != "needs_input"
                or result.get("status") == "failed" and reason != "execution_failed"):
            raise ValueError("result status differs from budget stop reason")
    if value["quota_status"] not in {"fulfilled", "finished", "running"}:
        status, reason = result.get("status"), value["shortfall_reason"]
        if (status == "needs_input" and reason != "needs_input"
                or status == "failed" and reason != "execution_failed"
                or status in {"completed", "partial", "exhausted"} and reason not in {
                    "time_exhausted", "candidates_exhausted", "attempt_limit"}
                and not (brief.get("domain") == "kernel" and status == "partial" and reason == "partial_delivery")):
            raise ValueError("result status differs from round shortfall reason")
    if (value["allocation_id"], value["assigned_rounds"]) != (expected["allocation_id"], expected["assigned_rounds"]):
        raise ValueError("result allocation mismatch")
    module, name = plan["allocations"][brief["domain"]]["validator"].split(":")
    verified = getattr(importlib.import_module(module), name)(brief, Path(run_dir), value)
    if verified != value:
        raise ValueError("round_usage differs from verified persisted state")
    return value
```

`src/domain_agents/kernel/round_budget.py` 第 22～24 行
```python
STATE_REF = "states/"
# 与 Engine 默认 e2e_reserve_s 一致：进入收尾窗口才允许申报 time_exhausted
RESERVE_SECONDS = 900.0
```

`src/domain_agents/kernel/round_budget.py` 第 63～75 行
```python
def verify_usage(brief, run_root, claimed=None):
    """重放 states/ 状态链独立验账；返回值与 claimed 不符即被外层判伪。"""
    if claimed is not None and claimed["state_ref"] != STATE_REF:
        raise ContractError("unexpected Kernel round state reference")
    workspace = Path(brief["process"]["workspace_dir"]).resolve()
    if not (workspace / "states").is_dir():
        raise ContractError("missing state chain (states/)")
    reason = claimed["shortfall_reason"] if claimed else None
    if reason == "time_exhausted":
        control = (brief.get("process") or {}).get("budget_control") or {}
        deadline = control.get("deadline_epoch")
        if not isinstance(deadline, (int, float)) or deadline - time.time() > RESERVE_SECONDS:
            raise ContractError("time exhaustion differs from the original deadline")
```

</details>

### D07　正常报校验错会被拒，验收器自己抛异常反而可能成功

**P0 · 可能漏验**　正常返回 `validation_errors` 不会进入降级逻辑。若未预期的异常逃出普通收集，外层会尝试降级。只要能读到任务书、进程记录和结果，并通过通用交付校验，就有机会返回 `succeeded`，附 `degraded_collect`。

**失败后果**　这里清理和进程回收只尽力执行。降级分支自身没有完整补做退出、实机安装、用量和后置验证检查。异常发生得早，可能还没跑到这些步骤。不能推断每次降级一定缺了所有检查，必须知道故障发生在哪一步。

**建议改法**　保留结果抢救能力，把抢救成功记为“已取回、待复验”。持久化每项已完成证据。缺任何必要检查就从该项恢复，展示或统计失败可以告警，不能用通用结构校验替代安装确认。

**验收例子**　让专用安装核验器抛一个未被普通分支捕获的异常，同时保留合法 JSON。系统要保存候选和异常，不得直接把本次交付作为已验收版本移交。

<details>
<summary>展开 D07 关键源码（4 段）</summary>

`src/tuner/executors/domain.py` 第 1532～1547 行
```python
    try:
        return _collect_impl(context, deps)
    except Exception as exc:  # noqa: BLE001 — 降级面见函数 docstring
        # 降级会吞掉异常（任务判 succeeded），traceback 必须留档；复用
        # dispatcher 的落盘面（同一条 logs/task-failures.log，同一格式），
        # 局部导入避免 tasks↔executors 的模块级环。
        try:
            from tuner.tasks.dispatcher import _log_task_failure

            _log_task_failure(Path(deps.run_dir), context.task, exc)
        except Exception:  # noqa: BLE001 — 诊断面自身故障不拦降级
            pass
        degraded = _degraded_collect(context, deps, exc)
        if degraded is not None:
            return degraded
        raise
```

`src/tuner/executors/domain.py` 第 1572～1587 行
```python
        brief = json.loads((workspace / BRIEF_FILE_NAME).read_text(encoding="utf-8"))
        record = read_spawn_record(workspace)
        if not isinstance(brief, dict) or record is None:
            return None
        result_path = Path(str(record.get("result_path") or ""))
        if not result_path.is_file():
            return None
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            return None
        if verify_domain_result(brief, result):
            return None
        try:
            good, rejected = load_result_proposals(workspace, result)
        except Exception:  # noqa: BLE001 — 提案面只影响计数，不拦降级收账
            good, rejected = [], []
```

`src/tuner/executors/domain.py` 第 1592～1599 行
```python
        try:
            _cleanup_model_services(brief, deps.run_dir)
        except Exception:  # noqa: BLE001 — 清理失败降级，不拦降级收账
            pass
        try:
            reaped = reap_by_mark(str(record.get("reap_mark") or ""))
        except Exception:  # noqa: BLE001 — 收割失败只影响 reaped_pids 读数
            reaped = []
```

`src/tuner/executors/domain.py` 第 1613～1626 行
```python
        return succeeded(
            artifacts=[artifact(run_rel, "domain_result")],
            metrics={
                "status": result.get("status"),
                "proposals": len(good),
                "proposals_rejected": rejected,
                "reaped_pids": reaped,
                "pid": record.get("pid"),
                "degraded_collect": reason,
            },
            evidence=[{"path": run_rel, "fields": ["status", "proposals"]}],
        )
    except Exception:  # noqa: BLE001 — 降级失败就走原异常
        return None
```

</details>

## E　重试、后置测量和切阶段，哪些路径会丢成果或停掉整次实验

|编号|问题|可能后果|建议优先级|
|---|---|---|---|
|E01|同样点一次“重试”，可能直接复用上次被拒的结果|无效重试或一次阻塞|P0|
|E02|Air 重试把文件隔离，收尾检查点却还引用旧路径|恢复再次失败|P0|
|E03|哪种退出第一次就阻塞，哪种要重复两次才阻塞|可能一次阻塞|P1|
|E04|任务、角色、调度器各有次数限制，先到哪条决定最终表现|重试、累计阻塞或停滞|P1|
|E05|后置验证可能根本没跑，或者已安装才发现不能复测|漏测或单项失败|P1|
|E06|测量已经结束，善后失败仍会阻塞移交|可能一次阻塞|P1|
|E07|needs_input 是等外部材料，还是已经用完轮数|可能阻塞整次|P1|
|E08|Kernel 已失败还能进超参，整次实验照样正常结束|可能无提示丢失成果|P0|
|E09|各阶段都可能因预算停止或已登记文件变更而中断|拒发、请求停止或阻塞|P1|

### E01　同样点一次“重试”，可能直接复用上次被拒的结果

**P0 · 无效重试或一次阻塞**　受监管入口重试先比交接任务书整个对象、任务书及结果路径、非空回收标记和正整数 PID。对不上就设置 `human_required`。即使前面的配额检查认定同一调用，这里仍可能被动态字段差异挡住。

**失败后果**　若旧结果能通过通用验收且无原退出错误，可能直接回 `already_finished`。这里没有替调用者重做安装和用量验证。若上次失败恰在这两处，而证据未变，再收集同一份结果很可能重复报错。

**建议改法**　记录上次失败步骤和输入摘要。原件未变且错误可确定复现时，返回具体补件或修复动作。只缺实机核验则补读，只缺用量则补账。涉及执行身份、授权或工作区变化仍阻止复用。

**验收例子**　同一份用量冲突结果重复收集，第二次应定位未解决项，不增加真实优化尝试次数。改变授权节点后必须拒绝沿用旧交接。

<details>
<summary>展开 E01 关键源码（3 段）</summary>

`src/tuner/executors/domain.py` 第 929～946 行
```python
    retry = previous.get("kernel_exit_protocol") == 1 and int(params.get("spawn_attempt") or 1) > 1
    if retry:
        from domain_agents.kernel.contracts import read_json

        # A retry belongs to the original handoff. In particular, never rewrite
        # the frozen input if a caller supplies a different resource grant or plan.
        try:
            if (read_json(brief_path) != brief or previous.get("brief_path") != str(brief_path)
                    or previous.get("result_path") != str(result_path) or not previous.get("reap_mark")
                    or type(previous.get("pid")) is not int or previous["pid"] <= 0):
                raise ValueError("previous spawn record or frozen brief differs")
            prior_exit = _kernel_exit(previous, brief_path, deps)
        except (OSError, ValueError, KeyError) as exc:
            return failed(
                f"算子重试无法核对原委任状（{exc}）。请使用原 run 的 brief 和进程记录重提",
                ERROR_CONTRACT,
                metrics={"human_required": "重试与原委任状/进程记录对不上——机器不许改冻结面"},
            )
```

`src/tuner/executors/domain.py` 第 970～986 行
```python
    if result_path.is_file():
        kernel_failure = None
        if previous.get("kernel_exit_protocol") == 1:
            exit_report = prior_exit or _kernel_exit(previous, brief_path, deps)
            if exit_report["state"] == "failed":
                kernel_failure = exit_report["message"]
        verdict, gate_errors, quarantined_path = _gate_crash_recovery(
            brief, result_path, kernel_failure
        )
        if verdict == "accepted":
            return succeeded(
                metrics={
                    "already_finished": True,
                    "result_path": str(result_path),
                    "gate": "crash_recovery",
                }
            )
```

`src/tuner/executors/domain.py` 第 554～562 行
```python
    if result is not None:
        errors = [
            f"{e.field}: {e.message}"
            for e in verify_domain_result(brief, result)
        ]
    if kernel_failure:
        errors.append(kernel_failure)
    if not errors:
        return "accepted", [], None
```

</details>

### E02　Air 重试把文件隔离，收尾检查点却还引用旧路径

**P0 · 恢复再次失败**　旧结果不合格或旧退出明确报错时，父进程将原结果改名为带 .rejected-时间戳 的文件，指标里记录新路径。若续跑有 `launcher-finalization.json` 且无正式交付回执，启动器会直接重做收尾，先读已提交终态中的旧结果引用，再验证三份摘要和交互账。

**失败后果**　Air 第 1954～1957 条事件进行了隔离。第 1960 条恢复读原引用失败，尚未开始比摘要。第 1962～1963 条 Kernel 失败后切到超参。第一处版本问题触发拒收，第二处引用断裂让复核机会也丢了。修复路径本身不会消除身份冲突。

**建议改法**　把原结果、终态、提案、候选文件、检查点作为不可变归档保留。拒收状态另记。兼容旧隔离文件时按调用编号和检查点摘要定位原件。规范化副本有独立摘要和更正理由，未经重新审查不能替换已批准版本。

**验收例子**　重放“版本冲突 → 隔离 → 恢复”。先找回原件并准确重现版本差异，再在核实环境后重审。全过程不重复调用 SDK，不重复计入交互次数。

<details>
<summary>展开 E02 关键源码（5 段）</summary>

`src/tuner/executors/domain.py` 第 563～570 行
```python
    quarantined = result_path.with_name(
        f"{result_path.name}.rejected-{time.time_ns()}"
    )
    try:
        result_path.rename(quarantined)
    except OSError:
        return "quarantine_failed", errors, None
    return "quarantined", errors, quarantined
```

`src/tuner/executors/domain.py` 第 998～1003 行
```python
        quarantine_metrics = {
            # 记改名后的证据件路径（原路径 rename 后已不存在——审计面
            # 跟指标走要能走到证据）
            "quarantined_result": str(quarantined_path or result_path),
            "quarantine_reasons": gate_errors[:6],
        }
```

`src/domain_agents/kernel/launcher.py` 第 59～61 行
```python
    checkpoint_path = context.writable(context.evidence / FINALIZATION_CHECKPOINT)
    if resume and checkpoint_path.is_file() and not (context.evidence / DELIVERY_RECEIPT).exists():
        return await _resume_finalization(context, checkpoint_path, cleanup, review, progress_store)
```

`src/domain_agents/kernel/launcher.py` 第 194～196 行
```python
    result_data = read_json(context.writable(
        context.workspace / tip.data["results"]["kernel_result_ref"]))
    return tip, result_data
```

`src/domain_agents/kernel/launcher.py` 第 204～216 行
```python
    checkpoint = read_json(checkpoint_path)
    tip, result_data = _terminal_delivery(context)
    expected = {"brief_sha256": digest(context.brief), "terminal_sha256": tip.sha256,
                "result_sha256": digest(result_data), "sdk_status": "completed"}
    if any(checkpoint.get(key) != value for key, value in expected.items()):
        raise ContractError("Kernel finalization checkpoint differs from the frozen delivery")
    before, total = checkpoint.get("turns_before"), checkpoint.get("turns_used")
    usage = checkpoint.get("usage")
    turns = usage.get("num_turns") if isinstance(usage, dict) else None
    if (type(before) is not int or type(total) is not int or not 0 <= before <= total
            or type(turns) is not int or turns != total - before
            or read_turns(context.workspace) not in {before, total}):
        raise ContractError("Kernel finalization checkpoint differs from the turn ledger")
```

</details>

### E03　哪种退出第一次就阻塞，哪种要重复两次才阻塞

**P1 · 可能一次阻塞**　父进程处理失败退出时，先检查瞬时网关分类和 `stop_source`。命中会跳过此处人工判定，但之后的清理失败仍能阻塞。其余情况下 `invalid_brief`、`invalid_state` 或非空 `checkpoint_error` 可以直接要求人工处理。

**失败后果**　其他退出若与前一次归档的 reason、message、`exit_code`、signal 逐项相同，也可能要求人工。报错里只多一个时间戳就可能识别不出同因。普通字段拒收并不必然进入这个退出比较。

**建议改法**　将错误分类与完整诊断文本分开。按失败步骤、规范化错误码和未变的关键输入判定是否可重复。临时读盘错误有限重读。归属冲突或检查点证据确实坏了保留人工阻塞，给出可恢复版本。

**验收例子**　同一字段错误只变时间戳应识别为同因。两次临时网络失败不应被误认成任务书损坏。无法确认清理时仍阻塞交接。

<details>
<summary>展开 E03 关键源码（4 段）</summary>

`src/tuner/executors/domain.py` 第 1409～1412 行
```python
_KERNEL_UNFIXABLE_REASONS = {
    "invalid_brief": "冻结委任状本身不可用——重试同一份必同死",
    "invalid_state": "恢复前的状态门拒收——重试换不出别的结果，要人裁工作区现状",
}
```

`src/tuner/executors/domain.py` 第 1427～1429 行
```python
def _same_kernel_death(left: dict[str, Any], right: dict[str, Any]) -> bool:
    keys = ("reason", "message", "exit_code", "signal")
    return bool(left) and all(left.get(k) == right.get(k) for k in keys)
```

`src/tuner/executors/domain.py` 第 1461～1473 行
```python
    if error_class == ERROR_GATEWAY_TRANSIENT:
        return ""
    if report.get("stop_source"):
        return ""
    unfixable = _KERNEL_UNFIXABLE_REASONS.get(str(report.get("reason") or ""))
    if unfixable:
        return unfixable
    checkpoint_error = report.get("checkpoint_error")
    if checkpoint_error:
        return f"检查点读不出（{checkpoint_error}）——续跑的依据已坏"
    if _same_kernel_death(_kernel_exit_archive(workspace, spawn_attempt), report):
        return "续跑后死因与上一尝试逐键一致——换不出路"
    return ""
```

`src/tuner/coordinator.py` 第 1549～1559 行
```python
    def _apply_task_failure(self, outcome, kind, error, metrics) -> bool:
        human_required = str((metrics or {}).get("human_required") or "")
        repeated = self._repeated_failures(outcome.phase, outcome.round_no, kind)
        if not human_required and repeated < MAX_KIND_FAILURES:
            return False
        reason = f"一败即停（判据：{human_required}）" if human_required else f"已失败 {repeated} 次（L4 熔断账）"
        outcome.stop_reason = "blocked"
        outcome.detail = (f"{kind} 在 {outcome.phase} 第 {outcome.round_no} 轮{reason}：\n{error}\n"
                          "排除原因后 resume --unblock 续跑，失败计数自解除时刻重起")
        self._record_stop("blocked", outcome.detail)
        return True
```

</details>

### E04　任务、角色、调度器各有次数限制，先到哪条决定最终表现

**P1 · 重试、累计阻塞或停滞**　执行器只对 timeout、`resource_busy`、`transient_io` 等列出的临时错误默认最多执行两次，已返回成功也可能因超时改判失败。Kernel 角色通常总共两次机会，人工停止另算。协调器按同阶段、同顶层轮号、同任务类型的有效失败累计到三次会阻塞。

**失败后果**　进入空闲处理时连续三次无进展又是独立的 `stalled`。两次角色拒收可以先耗尽角色机会进入阶段决策，未到三次同类任务失败。反过来，装配反复失败可能一次模型都没调就已阻塞。

**建议改法**　分别记录底层动作次数、模型实际启动次数、收尾补验次数、同类失败计数，以及等待的具体条件。只读操作可以有限重试，写入超时先确认真实状态。给清理和补验独立上限。

**验收例子**　用同一返回做两次收集，用一次网络超时触发任务重试。监控应明确展示真正做了几次优化及最后是哪条计数规则触发。

<details>
<summary>展开 E04 关键源码（7 段）</summary>

`src/tuner/tasks/dispatcher.py` 第 59～63 行
```python
RETRYABLE_ERROR_CLASSES: frozenset[str] = frozenset(
    {"timeout", "resource_busy", "transient_io"}
)
DEFAULT_MAX_ATTEMPTS = 2
DEFAULT_TIMEOUT_SEC = 1800
```

`src/tuner/tasks/dispatcher.py` 第 316～320 行
```python
        for attempt in range(1, self.max_attempts + 1):
            task.attempt = attempt
            result = self._run_once(task, lease, extra)
            if result.ok or result.error_class not in RETRYABLE_ERROR_CLASSES:
                break
```

`src/tuner/tasks/dispatcher.py` 第 379～388 行
```python
        if result.ok and elapsed > timeout:
            # 执行器未自行超时但已超预算，记为超时以便上层处理
            result = TaskResult(
                status="failed",
                error=f"执行耗时 {elapsed:.0f}s 超过上限 {timeout}s",
                error_class="timeout",
            )

        self._commit(task, result, elapsed=elapsed)
        return result
```

`src/tuner/phases/domain_machine.py` 第 237 行
```python
MAX_DOMAIN_SPAWN_ATTEMPTS = 2
```

`src/tuner/phases/domain_machine.py` 第 458～478 行
```python
    attempts = int(inputs.get("spawn_attempts") or 0)
    human_stops = int(inputs.get("human_stopped_deaths") or 0)
    detail = {"spawn_attempts": attempts, "human_stopped_deaths": human_stops}
    if (
        attempts - human_stops < MAX_DOMAIN_SPAWN_ATTEMPTS
        or inputs.get("death_stopped_by_human")
    ):
        return _decision(
            DOMAIN_SPAWN,
            DomainReason.RESULT_REJECTED_RETRY,
            inputs,
            gates={"retry_budget": True},
            detail=detail,
        )
    return _decision(
        DOMAIN_CONTROL,
        DomainReason.ROUND_FAILED,
        inputs,
        gates={"retry_budget": False},
        detail=detail,
    )
```

`src/tuner/coordinator.py` 第 68～74 行
```python
MAX_IDLE_TICKS = 3

# 同一动作在同一阶段同一轮内允许的失败次数。派发层已对基础设施类失败重试过，仍
# 反复失败说明问题不在偶发因素；规划器每 tick 会重派同一步，若不设限会一直空转。
# v7 S2b 起「失败次数」指 L4 熔断账：L1–L3 经 ladder.breaker_rows 摘出（L2 崩溃
# 残留连簇摘首笔、L3 停派窗族整族）——判据单源见 ladder.py。
MAX_KIND_FAILURES = 3
```

`src/tuner/coordinator.py` 第 1696～1707 行
```python
        if outcome.progressed:
            self._idle_ticks = 0
            return outcome
        self._idle_ticks += 1
        if self._idle_ticks >= MAX_IDLE_TICKS:
            outcome.stop_reason = "stalled"
            outcome.detail = (
                f"{outcome.phase} 阶段连续 {self._idle_ticks} 个 tick 无任务可派且"
                "出口条件未满足，疑有门禁输入缺失"
            )
            self._record_stop("stalled", outcome.detail)
        return outcome
```

</details>

### E05　后置验证可能根本没跑，或者已安装才发现不能复测

**P1 · 漏测或单项失败**　只有启用了这次调用的后置验证，才走该路径。新协议下收集成功且恰好一份提案时冻结目标。冻结异常写 `target_error`，测量项失败。无目标也无目标错误时记 `skipped_no_candidate`，调度任务本身仍可以成功。

**失败后果**　快照有文件时，后置部署还要求 `serving_flags` 和 env 与基线完全一致。若同时改了文件与启动参数，可能安装已完成才发现不符合测量条件。普通测试失败通常不撤销安装。这里是 Kernel 随附的测量，后续 `FINAL_BENCH` 另行执行。

**建议改法**　安装前按已启用的验证方式检查快照可测性。单独展示未启用、无候选、目标冻结失败、测量失败、测量通过。清理确认后允许只补测。没有结果时不得写成零收益。

**验收例子**　一个候选同时改文件和环境，应在首次写入前暴露冲突。负向结果没有候选时，界面必须显示未测，即使任务行是 `succeeded`。

<details>
<summary>展开 E05 关键源码（5 段）</summary>

`src/tuner/executors/post_run_verifier.py` 第 30～33 行
```python
    role = config.document["roles"].get(entry.sdk_role)
    if role is None:
        raise ValueError(f"Unknown SDK role {entry.sdk_role!r} in {path}")
    values = {f"post_run_{item}_test": role.get(f"post_run_{item}_test", False) for item in ITEMS}
```

`src/tuner/executors/domain.py` 第 1814～1826 行
```python
        target = {}
        if verification.get("protocol") and result.ok and metrics.get("proposals") == 1:
            from tuner.executors.post_run_target import freeze

            try:
                target["target"] = freeze(deps.run_dir.resolve(), brief_path.resolve(), result_path.resolve())
            except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
                target["target_error"] = str(exc)
        metrics["post_run_book"] = {**verification, **target, "run_id": extra.get("run_id", deps.run_dir.name),
                                    "invocation_id": record["reap_mark"], "slot": slot,
                                    "terminal": terminal, "agent_status": status,
                                    "delivery_refs": [entry["path"] for entry in result.artifacts
                                                      if result.ok and entry.get("path")]}
```

`src/tuner/executors/post_run_verifier.py` 第 288～292 行
```python
        if not book.get("target"):
            if book.get("target_error"):
                metrics.update(status="failed", detail=book["target_error"])
            else:
                metrics.update(status="skipped_no_candidate", detail="No accepted delivery to verify")
```

`src/tuner/executors/post_run_verifier.py` 第 158～165 行
```python
def _execution_result(root, marker, metrics):
    refs = [marker.relative_to(root).as_posix(), *metrics.get("evidence_refs", [])]
    artifacts = [artifact(ref, "post_run_evidence") for ref in refs]
    if metrics["status"] in {"succeeded", "skipped_no_candidate"}:
        return succeeded(metrics=metrics, artifacts=artifacts)
    result = failed(metrics.get("detail", metrics["status"]), f"verification_{metrics['status']}", metrics=metrics)
    result.artifacts = artifacts
    return result
```

`src/tuner/executors/post_run_target.py` 第 280～289 行
```python
    elif proposal["kind"] == "config_snapshot":
        _snapshot_plan(plan, brief, proposal["change"])
        if proposal["change"]["files"]:
            if (proposal["change"]["serving_flags"] != brief["baseline_reference"]["effective_config"]["serving_flags"]
                    or proposal["change"]["env"] != brief["baseline_reference"]["effective_config"]["env"]):
                raise ValueError("Installed file delivery cannot change its frozen launch environment")
            from domain_agents.kernel.context import KernelContext

            context = KernelContext.from_brief(brief, root)
            _verify_installed_delivery(context, result, proposal)
```

</details>

### E06　测量已经结束，善后失败仍会阻塞移交

**P1 · 可能一次阻塞**　测量异常一般记录为 `failed` 或 timeout。程序先保存单项结果，再清理服务和进程，确认后第二次保存。清理失败或无法读取、持久化验证状态，会设置 `post_run_verifier_cleanup_pending`。

**失败后果**　协调器遇到这类 `blocked` 且带 `human_required` 的任务会停下。即使验证流程结束，原先 collect 的失败也可能被重新拿来判断。用户最后看到的报错未必来自测量本身。

**建议改法**　单独保存测量结果与清理结果。若测量成功且证据一致，恢复仅核查服务释放并补写确认。若原 collect 有独立问题，继续处理该问题。禁止把单次测量成功当作环境已释放。

**验收例子**　在测量完成后注入一次清理失败。恢复不重复测量，清理未确认前不准启动后继服务。

<details>
<summary>展开 E06 关键源码（3 段）</summary>

`src/tuner/executors/post_run_verifier.py` 第 322～344 行
```python
            except Exception as exc:
                metrics.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", detail=str(exc))
        metrics["elapsed_sec"] = round(time.monotonic() - started, 2)
        atomic_write_json(marker, metrics)  # Persist the outcome before any cleanup side effect.
    try:
        _finish_item(workspace, root, book, item, deployment, metrics)
    except Exception as exc:
        return _cleanup_pending(workspace, exc)
    metrics["cleanup_confirmed"] = True
    atomic_write_json(marker, metrics)
    return _execution_result(root, marker, metrics)


def execute(context, deps):
    if context.task.params["book"].get("protocol") == PROTOCOL:
        try:
            return _execute_real(context, deps)
        except Exception as exc:
            # An unreadable receipt or failure to persist a terminal result
            # must never be interpreted by the dispatcher as a clean handoff.
            result = blocked(f"Verification state cannot be reconciled: {exc}")
            result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
            return result
```

`src/tuner/executors/post_run_verifier.py` 第 168～172 行
```python
def _cleanup_pending(workspace, exc):
    atomic_write_json(workspace / "cleanup-pending.json", {"detail": str(exc)})
    result = blocked(f"Verification cleanup is unconfirmed: {exc}")
    result.metrics["human_required"] = "post_run_verifier_cleanup_pending"
    return result
```

`src/tuner/coordinator.py` 第 1631～1641 行
```python
                if result.status == "blocked" and result.metrics.get("human_required"):
                    outcome.stop_reason = "blocked"
                    outcome.detail = result.error
                    self._record_stop("blocked", outcome.detail)
                return True
            if (outcome is not None and row["state"] == "failed"
                    and Task.from_row(row).params.get("spawn_attempt")
                    == self._read_domain_state(outcome.round_no).get("spawn_attempts")
                    and row["task_id"] not in (self._unblock_stale_ids() or set())
                    and self._apply_task_failure(outcome, row["kind"], row["error"], metrics)):
                return True
```

</details>

### E07　needs_input 是等外部材料，还是已经用完轮数

**P1 · 可能阻塞整次**　Kernel 返回 `needs_input` 时通常转 `BLOCKED_KERNEL_NEEDS_INPUT`。若 `round_budget_fulfilled` 为真，允许推进后继或进入最终复测。这个布尔值来自计划汇总，不能由 Kernel 自报完成数直接推出。第二版按上限管理时汇总 fulfilled 固定为假。

**失败后果**　这意味着“确实缺材料”和“有更多候选但没有剩余授权”若都报 `needs_input`，可能把无需人工补料的情况停成人工等待。补输入流程允许按旧回执重开。不能把这条改名提示套到 Air 那种交付校验失败上。

**建议改法**　在任务结果里分开表达缺具体输入、候选耗尽、时间耗尽和达到轮数上限。真缺输入时列出缺失字段、文件与补交入口。额度已尽且能证明无需外部输入时按预算策略停止搜索，不靠人工改名。

**验收例子**　分别模拟缺模型文件与仅希望追加轮数。第一种不能自动跳过，第二种不应提示用户搬走已交结果。

<details>
<summary>展开 E07 关键源码（4 段）</summary>

`src/tuner/phases/domain_machine.py` 第 518～532 行
```python
    if slot == pm.KERNEL_SLOT_KEY:
        # 配额已履行后 kernel 报 needs_input＝"还要更多轮"（它自己已出
        # stop/quota_fulfilled 判定）：配额模式只走一遍分配好的链，不能再给它
        # 加轮——按链尽处理（有下一域就推进，否则按配额收口），不要扣死在停车。
        if inputs.get("round_budget_fulfilled"):
            next_phase = inputs.get("next_domain_phase")
            if isinstance(next_phase, str) and next_phase:
                return pm.Decision(
                    target=next_phase,
                    reason=pm.ExitReason.SWITCH_DOMAIN,
                    gate_results={"KA-1": False},
                    predicate_inputs=inputs,
                    detail=detail_text
                    + "——本次调用配额已履行（round_budget_fulfilled），按链序推进下一域",
                )
```

`src/tuner/phases/domain_machine.py` 第 556～565 行
```python
    return pm.Decision(
        target=pm.BLOCKED,
        reason="blocked_needs_input",
        gate_results={"KA-1": True},
        predicate_inputs=inputs,
        blocked_reason="BLOCKED_KERNEL_NEEDS_INPUT",
        detail=detail_text
        + f"——补齐所缺材料、移走/改名本次调用的交卷卷（{result_ref}）后 "
        "resume --unblock 再派（spawn 闸①见卷在场即不重跑）",
    )
```

`src/tuner/coordinator.py` 第 1193～1195 行
```python
            "round_budget_active": self._round_plan() is not None,
            "round_budget_fulfilled": bool(rounds and rounds["fulfilled"]),
            "budget_caps_active": bool(rounds and rounds.get("version") == 2),
```

`src/tuner/budget.py` 第 252～258 行
```python
    total = plan["time"]["total_s"]
    return {"version": 2, "total_rounds": plan["total_rounds"],
            "completed_rounds": sum(v.get("completed_rounds") or 0 for v in domains.values()),
            "fulfilled": False, "domains": domains, "excluded_domains": plan["excluded_domains"],
            "time": {**plan["time"], "ended_epoch": data.get("ended_epoch"),
                     "elapsed_s": max(0, task_end - plan["time"]["started_epoch"]),
                     "remaining_s": max(0, plan["time"]["deadline_epoch"] - task_end) if total is not None else None}}
```

</details>

### E08　Kernel 已失败还能进超参，整次实验照样正常结束

**P0 · 可能无提示丢失成果**　收集返回失败、拒收、缺失、过期或业务 `failed` 会进入重试判断。机会耗尽后可以形成 `failed`。通过补输入、时间和现场检查后，只要有后继，delivered、`no_proposals`、`exhausted`、`failed` 都能继续。没有后继时，配额模式还可能进入最终复测。

**失败后果**　Air 和 Qwen 都出现过 Kernel 失败后切超参。Air 第 2179 条最终组合跳过 Kernel，第 2189 条仍正常结束。继续本身有价值，真正的问题是下一阶段可能不知道自己接手的是原版、已验收候选，还是已写入但被拒的文件。

**建议改法**　移交前需要确认插件版本。全节点原版且资源干净时允许按策略跳过，明确显示未采用原因和候选位置。全节点候选且审查、安装、计量均通过时才按已采用移交。混合版本、无法核实或已装未验收时只补验或恢复原版。

**验收例子**　将失败场景分别放在写入前、写入一半、安装后用量拒收。第一种可明确降级，后两种未核实前绝不能自动带入超参或最终复测。

<details>
<summary>展开 E08 关键源码（3 段）</summary>

`src/tuner/phases/domain_machine.py` 第 419～444 行
```python
    if state == DOMAIN_COLLECT:
        outcome = inputs.get("collect_outcome")
        if outcome == "delivered":
            status = inputs.get("result_status")
            proposal_count = int(inputs.get("proposal_count") or 0)
            if status in ("completed", "partial"):
                if proposal_count > 0:
                    return _decision(
                        DOMAIN_CONTROL, DomainReason.RESULT_DELIVERED, inputs
                    )
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_NO_PROPOSALS, inputs
                )
            if status == "exhausted":
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_EXHAUSTED, inputs
                )
            if status == "needs_input":
                return _decision(
                    DOMAIN_CONTROL, DomainReason.RESULT_NEEDS_INPUT, inputs
                )
            # status=failed：进程纪律内重试一次
            return _retry_or_fail(inputs)
        if outcome in ("verify_rejected", "crashed", "expired", "missing"):
            return _retry_or_fail(inputs)
        return None  # still_running / 在途
```

`src/tuner/phases/domain_machine.py` 第 133～135 行
```python
CHAIN_ADVANCING_OUTCOMES = frozenset(
    {"delivered", "no_proposals", "exhausted", "failed"}
)
```

`src/tuner/phases/domain_machine.py` 第 659～682 行
```python
    next_phase = inputs.get("next_domain_phase")
    if (
        outcome in CHAIN_ADVANCING_OUTCOMES
        and isinstance(next_phase, str)
        and next_phase
    ):
        return pm.Decision(
            target=next_phase,
            reason=pm.ExitReason.SWITCH_DOMAIN,
            gate_results=gates,
            predicate_inputs=inputs,
            detail=f"域轮终局（{outcome}）＋链内未访域——链序前向推进"
            "（脊柱自判：五裁①）",
        )

    if inputs.get("budget_caps_active"):
        return pm.Decision(target=pm.FINAL_BENCH, reason=pm.ExitReason.STOP_EXHAUSTED,
                           predicate_inputs=inputs, gate_results={"allocation_chain_finished": True},
                           detail="角色链已结束；实际用量见 budget-usage.json；进入优化后基线对比")
    if inputs.get("round_budget_active"):
        reason = pm.ExitReason.STOP_ROUND_QUOTA if inputs.get("round_budget_fulfilled") else pm.ExitReason.STOP_ROUND_SHORTFALL
        return pm.Decision(target=pm.FINAL_BENCH, reason=reason,
                           predicate_inputs=inputs, gate_results={"allocation_chain_finished": True},
                           detail="已分配域链结束；配额履行情况见 budget-usage.json，进入优化后基线对比")
```

</details>

### E09　各阶段都可能因预算停止或已登记文件变更而中断

**P1 · 拒发、请求停止或阻塞**　token 预算明确耗尽可以拒发新任务。子进程在运行时，轮询器可写入与进程绑定的停止标记，宽限期后再请求停止。检测抛异常时这两段代码都可能继续。它与“Kernel 执行了多少轮”是两本账。

**失败后果**　另有跨阶段检查会比对当轮登记文件的摘要。已登记且在检查范围内的文件若被原地修改，可能触发 `BLOCKED_ROUND_ARTIFACT`。环境硬故障也可触发 `BLOCKED_ENV`。直接修改已登记的 JSON 来绕开拒收，可能引出新的阻塞。

**建议改法**　记录停止来源、预算读数和计量是否可靠。停止搜索时给取件与善后保留机会。修正交付时保留原文件，生成带原摘要和变更理由的新版本，重新走审查与登记。环境恢复只复查相关故障。

**验收例子**　在已登记结果旁生成更正副本。旧摘要应保持可核对，只有重新审查通过的版本可进入安装。预算停止时不得清掉未收集的提案。

<details>
<summary>展开 E09 关键源码（4 段）</summary>

`src/tuner/executors/domain.py` 第 772～781 行
```python
    try:
        if token_stop.should_stop(deps.run_dir):
            return failed(
                "token 预算已耗尽——拒发新车(改预算 resume --token-budget 续跑,"
                "停牌豁免不等于无限重试)",
                ERROR_ENVIRONMENT,
                metrics={"token_budget_exhausted": True},
            )
    except Exception:  # noqa: BLE001 —— 拒发面自身故障不拦发车主路径
        pass
```

`src/tuner/executors/domain.py` 第 1762～1775 行
```python
        try:
            if grace_deadline is None:
                verdict = token_stop.should_stop(deps.run_dir)
                if verdict:
                    mark = token_stop.mark_stop(
                        deps.run_dir, workspace, str(record.get("reap_mark") or ""), slot,
                        verdict=verdict)
                    if mark is not None:
                        grace_deadline = time.monotonic() + token_stop.TOKEN_STOP_GRACE_S
            elif time.monotonic() >= grace_deadline and _pid_alive(pid):
                from tuner.kernel_stop import stop_domain_attempts
                stop_domain_attempts(deps.run_dir, source=token_stop.STOP_SOURCE)
        except Exception:  # noqa: BLE001 —— 停牌面绝不拦轮询主路径
            pass
```

`src/tuner/coordinator.py` 第 1802～1814 行
```python
        for record in self.store.artifacts_by_round(round_no):
            path = str(record.get("path") or "")
            if not path or not record.get("sha256"):
                continue
            if int(record.get("size_bytes") or 0) > MAX_VERIFY_BYTES:
                unverified += 1
                continue
            ok, note = self.artifacts.verify(path)
            if not ok and "缺失" not in note:
                # 缺失由各阶段门禁按自己的语义处置（"尚未产出"与"产出后被删"在不同
                # 阶段含义不同）；此处只管"在、但不是原来那份"
                tampered.append(note)
        return tuple(tampered), unverified
```

`src/tuner/phases/predicates.py` 第 712～727 行
```python
    tampered = inputs.get("artifact_tamper")
    if tampered:
        shown = list(tampered)[:MAX_SHOWN_FIELD_ERRORS]
        detail = "产物与登记的摘要不符，判定依据不可信：" + "；".join(
            str(x) for x in shown
        )
        if len(tampered) > len(shown):
            detail += f"（另有 {len(tampered) - len(shown)} 条）"
        return _blocked("BLOCKED_ROUND_ARTIFACT", inputs, {}, detail)
    blocking = inputs.get("env_blocking")
    if blocking:
        shown = list(blocking)[:MAX_SHOWN_FIELD_ERRORS]
        detail = "环境已不足以继续：" + "；".join(str(x) for x in shown)
        if len(blocking) > len(shown):
            detail += f"（另有 {len(blocking) - len(shown)} 条）"
        return _blocked("BLOCKED_ENV", inputs, {}, detail)
```

</details>

## 建议的验收顺序

|先验证的场景|必须看到的结果|应当禁止的行为|
|---|---|---|
|Air 版本回显偏差与原件被隔离|按摘要找回六个文件，确认环境后只重做审查和安装|重新调优、用 unknown 放行所有版本、覆盖唯一原件|
|Qwen 无计划却多带用量|在写入前识别。确认从未授权后单独保存说明，实际授权冲突要补核|重复扣费、删除历史账、同一问题连续两次跑完整流程|
|服务环境与控制环境不同|在真实节点和容器识别包位置。服务下次启动时能核实实际加载的文件版本|写到另一个恰好能导入的 Python 环境|
|第二台机器断联、最后一份回执写失败|恢复后逐台展示原版、已写候选或未确认，原件和备份可找回|把未确认当作未写入，带混合版本去跑超参|
|父进程核验器异常或测量清理失败|候选可找回，未做完的核验有记录，恢复时只补缺项|把降级取回当完整验收、把验证跳过当测量通过|

**建议给每次尝试留下同一份诊断记录。** 至少应能回答六个问题。首次失败在哪一步，具体字段的期望值和实测值是什么，候选保存在何处，哪些节点已改动，失败后允许继续什么操作，下一阶段实际接收哪套文件。后来的清理或恢复错误应追加记录，不能覆盖首次拒收原因。
