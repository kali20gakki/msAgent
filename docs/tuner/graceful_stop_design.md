<!-- 本文件是停机收队统一化的设计文档（v2），随 feat/tuner-graceful-stop 分支入仓。
实现落点：步 0（cli.py 主线程直调）/步 1（graceful_stop.py＋Coordinator.run 收口）/
步 2（kernel_stop 统一收队＋CLI 三接线）/步 3（孤儿服停＋--grace 40s）。
验证：Windows A/B 全量对拍零新增＋1.95 真机工单 T1–T7（POSIX 全链），
真机判读详见 PR 描述「功能验证」。 -->

# 编排器停机收队统一化方案 v2（SIGTERM 落账 + 子进程统一收队）

状态：**草案 v2**。本文取代 `docs/方案设计/1123/tuner-编排器停机收队统一化方案-1123.md`（下称 1123 版）。
码面基线 `origin/tuner-orchestration` @ **d4a4b4d**，全部行号引此（1123 版引 ed184a9；其间仅 d4a4b4d 一提交动了 coordinator.py〔+83，progress 账钩子〕，其余被引文件行号逐一复核未漂移，coordinator.py 行号已按下表刷新）。全文判据引自装机源码，不凭转述。1123 版的调研结论（八项，见 §11 修订记录）已逐条在 d4a4b4d 上复核：**七项原样成立、一项（§3 线程模型）为 1123 版的致命错误，v2 以步 0 修正**。

## 0. 一句话结论

与 1123 版同源：当前没有「编排器退出 → 子进程统一收尾」的挂点，且是刻意设计（子进程故意脱管＋租约记账＋显式收队，崩溃恢复优先）；两个真破洞也不变——①`tuner stop` 的 SIGTERM 名为正常停止实为无声暴毙（`process.py:218` 注释与现实不符），②除 kernel 外没有路径补杀非 kernel 域在飞子进程。消费面仍然等在那里：`_record_stop`（`coordinator.py:1959`）里 `stopped` 触发 `finalize_usage`、`round_budget.py:205` 把 `stopped` 映射 `cancelled`，而全库 `_record_stop` 调用面只有 crashed/budget_exhausted/paused/blocked/closed/stalled——**stopped 有消费者、零生产者**。v2 补上这个生产者，并修正 1123 版没看见的两件事：**run/resume 跑在 worker 线程（信号装不上，步 0 先修）**；**停机序列自身要有时长预算**（`stop --grace` 10s 会把 30s 停服梯掐成 SIGKILL 半截账）。

## 1. 现状判据（d4a4b4d 行号）

子进程侧（全 spawn 点故意脱管，无 PDEATHSIG/Job Object/atexit）：

| 子进程 | 起法 | 记账 | 编排器死后的收敛方 |
|---|---|---|---|
| 域/kernel 插件 | `executors/domain.py:477-478`（`start_new_session`/`DETACHED_PROCESS`） | `domains/<slot>/cM-rN/spawn.json`（pid/reap_mark/deadline） | 自停预算 env（`domain.py:18` `TUNER_DOMAIN_E2E_TIMEOUT_S`）＋「有人 resume 后 collect 跑杀梯」（`domain.py:1331-1338`） |
| kernel 插件 | 同上＋exit protocol | `kernel/cM-rN/spawn.json` | **唯一有补杀**：`stop_kernel_attempts`（`kernel_stop.py:187`），接线于 `cli.py:909/931/1213` |
| vLLM 服务 | `resources/service.py:143-151` | `baseline/serve.pid`＋lease | 正常停泊经 `_release_service`（`coordinator.py:2021`）；硬杀后无人收（`reconcile.py` 只在已死时清账） |
| 同步脚本/探针 | `subprocess.run` 带 timeout | — | POSIX 直属子进程父死后 reparent 到 init、活到自身 timeout 兜底自灭（措辞修自 1123 版的「随调用方消亡」） |

编排器自己的退出路径——**新增一列：跑在哪个线程**（1123 版缺失的关键事实）：

| 退出路径 | 线程 | 今天发生什么 |
|---|---|---|
| 正常终态 / `crashed` | worker | `_record_stop`（`coordinator.py:1959`）落账＋停服＋放租约；在飞插件子进程不动 |
| Ctrl+C | 主线程 | **`handle_tuner_command` 经 `asyncio.to_thread(_run)`（`cli.py:335/339`）把 run/resume 放进 worker 线程**——主线程 KeyboardInterrupt → `app.py` `sys.exit(0)` 裸退，worker（daemon 线程）被切死，零记账；仅 follow 前台形态例外（`cli.py:1198-1213` 转发 SIGTERM＋kernel 扫尾） |
| `tuner stop`（SIGTERM） | worker | 编排器无信号 handler → 立即死，零记账（不落 `run_stopped`、不停服、不放租约）；之后 `stop_kernel_attempts` 只扫 kernel 面 |
| SIGKILL / 掉电 | — | 物理边界，本方案不解决（§10） |

信号素养的讽刺面不变：kernel `lifecycle.py`、`target_worker.py`、`model_service/worker.py` 都装了 SIGTERM/SIGINT handler，编排器自己没有。

## 2. 设计不变式

1. **脱管与崩溃恢复保持原样**。spawn.json 仍是跨重启挂钩；不加「父退子随灭」，只补「有人明确要求停（stopped）时，把收尾做完」。
2. **停泊不清场**。`paused`/`blocked`/`budget_exhausted`/`crashed` 一律不扫子进程（resume 接管在飞子进程依赖 spawn 崩溃恢复闸与 `still_running` 复用）。**只有 `stopped`（人已表态硬停）才收队**。`stopped` 与它们同属可 resume 的停泊语义、不触发 auto-retire（`_record_stop` 只对 `closed` 触发 `_auto_retire_on_close`，`coordinator.py:1990`）——resume 无 stop_reason 门（仅拒 retired、blocked 需 `--unblock`），stopped 可续跑是「收队幂等、resume collect 补刀」兜底成立的前提，1123 版未说破，此处定为显式契约。
3. **平台不对称如实记录**。POSIX 温和信号；Windows 对非子进程只有 `TerminateProcess`（`process.py:242-259`）——Windows 档 1 不生效，档 2 CLI 侧收队照跑。
4. **fail-soft 且分段**。落账/收队/停服/租约**各自独立 try**（1123 版样例把收队与落账合并在一个 try 里，落账一炸收队全跳——v2 修正）；对死 pid 幂等、重复调用幂等；单工作区失败不拦其余。
5. **第二次信号＝强杀逃生门**。首次触发即把 **SIGTERM 与 SIGINT 两个** handler 都还原 `SIG_DFL`（1123 版只还原本次 signum——SIGTERM 收尾中按 Ctrl+C 会在 except 块内部二次抛 BaseException 冒穿 `run()`，既非「立即硬死」也无任何记账，v2 修正为任意第二击即硬死）。
6. **（新增）停机序列自身有界**。stopped 收口按固定次序＋每段预算执行，总预算决定 `stop --grace` 缺省；SIGKILL 截断时按「关键账已先落」设计降级（§6）。

## 3. 步 0（前置）：run/resume 主线程化

**1123 版的致命错误**：其 §3.2 断言「协调循环本身是同步驱动、主线程可装 handler」——实际 `cli.py:335` `return await asyncio.to_thread(_run, args)`、`:339` 同款 resume。协调循环在 worker 线程：

- 在 `Coordinator.run()` 里 `install()` → 非主线程 `signal.signal` → ValueError → 返回 False → **生产主路径（含 detach 子进程、follow 自起子进程）档 1 永不生效**，只有测试直调 `Coordinator.run()` 才装得上；
- 就算把 install 挪到 bootstrap，主线程抛 StopRequested 只中断事件循环（阻塞在 `to_thread` 的 await 上），worker 毫发无损；异常冒穿 `asyncio.run`，`app.py` 只捕 `KeyboardInterrupt` → tracebar 硬退＋零记账，比现状更糟。

**修法（v2 步 0）**：`cli.py:335/339` 两行改直调——`return _run(args)` / `return _resume(args)`。依据：

- agent 调起是 per-call `asyncio.run`（`domains/sdk_entry.py:174`）自建事件循环，**不依赖** bootstrap 主循环；
- bootstrap 主循环在 run 期间本无并发依赖——`follow`/`status`/`stop` 等 handler 早就是同步直调进协程的先例（`cli.py:346-353`），阻塞主循环是现行形态；
- 顺带治好现行 Ctrl+C 的真实死法（主线程退、daemon worker 被切、零记账）。

风险照录：事件循环在整个 run 期间被阻塞（与 follow 现状同级）；未来任何想挂到主循环的后台任务不能再走这条路。`install()` 保留「非主线程返回 False」的防御（测试环境直调仍可能非主线程），但步 0 后生产路径必在主线程，该防御退化为保险而非常态。

## 4. 档 1：SIGTERM/SIGINT 落账停机

### 4.1 机制

新模块 `src/tuner/graceful_stop.py`（与 1123 版同，仅逃生门改双信号）：

```python
class StopRequested(BaseException):
    """停机请求（信号面抛出）。BaseException——不许被任务层 except Exception 吞掉。"""

_previous: dict[int, Any] = {}

def install() -> bool:
    """POSIX 注册 SIGTERM/SIGINT → raise StopRequested；非主线程/Windows 返回 False。"""
    if os.name == "nt":
        return False
    def _raise(_signum, _frame):
        # 不变式5：首次触发即把两个信号都还原 SIG_DFL——任意第二击＝硬死，
        # 堵住「跨信号第二击在 except 块内二次抛出冒穿 run()」的未定义形态
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_DFL)
        raise StopRequested(_signum)
    for signum in (signal.SIGTERM, signal.SIGINT):
        _previous[signum] = signal.signal(signum, _raise)
    return True

def uninstall() -> None:
    """还原先前 handler（follow 同款纪律，cli.py:1205）。"""
```

### 4.2 stopped 专用收口（次序与分段都变了，1123 版样例作废）

1123 版把 `StopRequested` 收口写成 `_record_stop("stopped") ＋ _sweep` 一个 try——两个错：落账炸则收队跳（违反 fail-soft）；且 `_record_stop` 内含 30s 停服梯，排在收队前面会让域 agent 多烧 30 秒。v2 改为**专用有序收口**，各段独立 try：

```python
# coordinator.py 新增（_record_stop 旁）
def _stop_gracefully(self, detail: str) -> None:
    """stopped 专用收口：关键账最先落，花钱的最先杀，慢的最后等。"""
    try:    self._write_stop_account("stopped", detail)      # ① 亚秒（§6）
    except Exception: pass
    try:    self._sweep_spawned_children(source="sigterm")   # ② ≤7s（§5）
    except Exception: pass
    try:    self._release_service("stopped")                 # ③ ≤31s（§7）
    except Exception: pass
    try:    self.resources.release_all()                     # ④ 亚秒
    except Exception: pass

def _write_stop_account(self, reason, detail) -> None:
    """从 _record_stop 抽出的记账三件套：run_stopped 事件＋stop_reason＋
    finalize_usage。_record_stop 照常调它（既有 reason 行为零变化）。"""
```

`Coordinator.run()`（`coordinator.py:213`）收口改造：

```python
def run(self, *, max_ticks=1000, deadline=None) -> RunOutcome:
    from tuner import graceful_stop
    installed = graceful_stop.install()
    try:
        return self._run_loop(max_ticks=max_ticks, deadline=deadline)
    except StopRequested as sig:
        # 人/停机闸要求停：落账在先（亚秒）、收队在后
        detail = f"收到信号 {sig}，硬停收口（已收队子进程、停服、放租约）"
        self._stop_gracefully(detail)
        return RunOutcome(self.machine.phase, self.machine.round_no,
                          self._ticks_done, "stopped", detail)
    except Exception as exc:
        return self._crashed_outcome(exc)
    finally:
        if installed:
            graceful_stop.uninstall()
```

- **handler 抛异常而非置旗**（1123 版理由成立，保留）：tick 可达分钟到小时级（`coordinator.py:284`「入口即一个 tick 边界：合法的暂停请求在此停泊」——pause 也只能等 tick 边界），置旗要等边界，`tuner stop` 的存在意义就是等不及；抛异常经 PEP 475 直接中断主线程阻塞中的 syscall，秒级响应。
- **docstring 转正**（`coordinator.py:232`）：BaseException 边界重述为——SIGINT/SIGTERM 经 StopRequested 落账走人；SystemExit 仍裸退（运行时要求走人）。
- `bootstrap/app.py` 的 `except KeyboardInterrupt` 分支装上 handler 后退化为最后保险，不动。
- `process.py:218` 注释转正：「SIGTERM 触发协调器 StopRequested 落账停机；Windows 对非子进程无温和信号，仍走 TerminateProcess」。

## 5. 档 2：统一收队（kernel 的待遇推广到全部域）

1123 版 §4 设计成立，原样保留，仅补两处：

- 新收队函数挂 `kernel_stop.py`：`stop_domain_attempts`（glob `domains/*/c*-r*/spawn.json`）与统一入口 `stop_spawned_children`（＝domain＋kernel，kernel 走既有 exit-protocol）；
- 归属复核（防 PID 复用误杀）：POSIX `environ[REAP_MARK]` 比对＋`getpgid(pid)==pid`；Windows `started_epoch`＋`GetProcessTimes`（`kernel_stop.py:23-41/44-59` 泛化）；杀法单源 `_terminate_spawned`→宽限→`_final_kill_spawned`（`domain.py:526-539`）；死活都 `reap_by_mark` 收割。
- 接线三处：`cli.py:909`（死 holder）、`cli.py:931`（活 holder）、`cli.py:1213`（follow Ctrl+C）的 `stop_kernel_attempts` 换 `stop_spawned_children`；收队宽限 5s（`KILL_GRACE_S=60` 是「结论已成立、挂死现场」的陪跑窗，硬停时人已表态，不沿用）。
- follow 自起模式下 child 已自己收队，follow 侧 30s wait 后的收队是幂等复核，保留。

## 6. 停机序列与时长预算（1123 版缺的一环）

stopped 收口四段预算与 `terminate_run`（`process.py:210` 起：SIGTERM → 轮询 `grace_seconds` → SIGKILL）的窗口关系：

| 段 | 内容 | 预算 |
|---|---|---|
| ① 记账 | `run_stopped` 事件＋`stop_reason`＋`finalize_usage`（stopped→`cancelled`） | 亚秒 |
| ② 收队 | TERM 全员 → 5s → KILL 全员 → `reap_by_mark` | ≤7s |
| ③ 停服 | `manager.stop()`：组 TERM → 30s（`GRACEFUL_STOP_TIMEOUT_SEC`，`service.py:31`）→ KILL | ≤31s |
| ④ 租约 | `release_all` | 亚秒 |

总上界 ≈ 39s＋余量。**`stop --grace` 缺省 10s（`cli.py:320`）→ 改 40s**。裁断理由：TERM 第一击即时送达、grace 只是「等多久才 SIGKILL」，不改变「立刻开始停」的体感；缺省 10s 在 ③ 实际跑梯时（stopped 落在 PRELUDE 内、服务是编排器自己拉的形态）必把 ③④ 掐成半截。要快的人显式 `--grace 5`。

**SIGKILL 截断形态照录（降级设计）**：① 已最先落——事件与 stop_reason 任何形态下保住；② 被 KILL 的遗留由下一次 `stop`/`resume` 的 collect 幂等补刀；③ 半停的服务由修 2b（§7）的孤儿服停补刀；④ 租约未放的由 resume 校准环节清（既有 reconcile 面）。**d4a4b4d 照录**：run-root `state.json` 现有 progress 账与 Workflow snapshot 双写者（RMW），SIGKILL 撕裂面多一个——progress fail-soft（显示面、不入判据），不改变结论，照记不修。

## 7. 修 2b：死 holder 的 stop 补停孤儿服务＋keep_service 词表落地

`cli.py:908-915` 死 holder 分支补：`serve.pid` 活 → `ServiceManager.stop()` → 释放卡与端口。

**keep_service_on_stop 决策落地（1123 版的决策记录与其实现路径相矛盾，v2 修正）**：1123 版 §5 说「豁免不扩展到显式硬停」，但其实现是 `_record_stop("stopped")` → `_release_service`，豁免判定（`coordinator.py:2035`）对**一切 reason** 生效——配置了该旗的 run 硬停照样不停服。v2 修法（最小面）：

```python
# coordinator.py:2035 改
if self.params.get("keep_service_on_stop") and reason != "stopped":
    return
```

既有 reason（blocked/budget_exhausted/paused/crashed/closed）的豁免行为**零变化**，只有 `stopped` 显式不豁免——「停泊后连服务排查现场」的口径与「tuner stop 是人明确说拆」互不侵犯。`keep_service_on_stop=true` 的 run stopped 总预算因 ③ 跳过而缩短，但不作为调小 `--grace` 缺省的理由（豁免不保证在场）。

## 8. 改动落点清单

| 文件 | 改动 | 性质 |
|---|---|---|
| `src/tuner/cli.py:335/339` | `asyncio.to_thread(_run/_resume)` → 直调（**步 0**） | 两行，档 1 前提 |
| `src/tuner/graceful_stop.py` | 新建：StopRequested＋install（双信号 SIG_DFL 逃生门）/uninstall | 纯增量 |
| `src/tuner/coordinator.py` | `_stop_gracefully`＋`_write_stop_account`（自 _record_stop 抽出，既有 reason 零变化）；`run()` 收口；`_release_service` 豁免词表；docstring（:232）转正 | 增量 |
| `src/tuner/kernel_stop.py` | `stop_domain_attempts`/`stop_spawned_children`（`_owned` 泛化） | 增量 |
| `src/tuner/cli.py:909/931/1213` | 三处换统一入口；死 holder 分支补停服 | 每处一两行 |
| `src/tuner/cli.py:320` | `--grace` 缺省 10→40 | 一行 |
| `src/tuner/cli.py:30` | `STOP_REASON_TEXT` 加 `"stopped": "人工硬停（信号收口；子进程已收队、服务已停、租约已放）"` 词条（1123 版漏） | 一行 |
| `src/tuner/process.py:218` | terminate_run docstring 转正 | 文档 |
| 测试 | `tests/tuner/test_graceful_stop.py`＋`test_domain_stop.py`（§9） | 新增 |

正常收口（closed）路径零改动；停泊类零改动；`tuner stop` 的 `as_json` 字段 `kernel_exits` 随统一入口改名为 `child_exits`（对外 CLI 面，同步改 follow/status 消费方；1123 版未提，v2 补）。

## 9. 回归用例（双向对照）

**步 0 面（新增）：**

| 场景 | 期望 |
|---|---|
| 前台 run 阻塞中 Ctrl+C | 从「零记账裸退」变「落账 stopped＋收队」（行为变化即用例断言）；退出码 1（`cli.py:426` 现行口径：stopped 不在 0 集） |
| run 期间主事件循环阻塞 | 无副作用断言（agent 调起 per-call asyncio.run 不依赖主循环） |

**信号/落账面：**

| 场景 | 期望 |
|---|---|
| POSIX SIGTERM → 前台/detached run | `run_stopped/reason=stopped`、`stop_reason=stopped`、收队、停服、放租约；退出码 1 |
| SIGTERM 落在 tick 内长 `subprocess.run` | PEP 475 秒级中断，落账不丢 |
| 收尾中第二次信号（**任意**，含跨信号） | `SIG_DFL` 立即硬死（逃生门） |
| SystemExit | 裸退保持 |
| Windows `tuner stop` | TerminateProcess 照旧（零记账不对称照录）；CLI 侧 `stop_spawned_children`＋停孤儿服照跑 |
| 非主线程 install | ValueError → False，退回现状 |

**收队面：**

| 场景 | 期望 |
|---|---|
| stopped＋活非 kernel 域子进程（spawn.json 活 pid、reap_mark 匹配） | TERM 组 → 5s → KILL 组 → `reap_by_mark` |
| stopped＋主 pid 已死但 daemonize 孙进程在场 | `reap_by_mark` 收割，不误杀 |
| 陈旧 spawn.json 的 pid 被无关进程复用 | 归属复核拒杀 |
| `paused`/`blocked`/`budget_exhausted`/`crashed` | 子进程一律不动 |
| closed 正常收口 | 收队 no-op、零事件、零行为差异 |
| `tuner stop` 连续两次 | 第二次全死 no-op |
| 死 holder stop＋活 vLLM | 服务停、端口释放 |
| `keep_service_on_stop=true` ＋ stopped | **服务照停**（豁免词表排除 stopped，1123 版决策记录的落地用例） |

**预算与截断面（新增）：**

| 场景 | 期望 |
|---|---|
| `stop --grace 1`（强制 SIGKILL 截断） | `run_stopped`＋`stop_reason` 已落；服务/子进程遗留由 resume 校准与下一次 stop 幂等补刀 |
| `stop --grace 40`（新缺省） | 四段全预算内完成，无 SIGKILL |

**恢复面（防回归，补 1123 版缺的 stopped 行）：**

| 场景 | 期望 |
|---|---|
| paused 带 in-flight 子进程 → resume | 子进程仍在、collect 继续收账 |
| crashed → resume | 在飞子进程被接管 |
| **stopped → resume** | 可续（无 stop_reason 门）；上一轮收队遗留由 collect 跑杀梯幂等补刀 |

**消费面回归：** `finalize_usage` 的 `stopped→cancelled` 映射（`round_budget.py:205`）；`STOP_REASON_TEXT` 文案渲染。

## 10. 实施切步（每步独立可验、可单独回退）

1. **步 0**：`cli.py:335/339` 主线程化。验证：步 0 面用例＋全量回归（无信号面改动，纯分派变化）。
2. **步 1**：graceful_stop 模块＋`run()` StopRequested 收口（`_stop_gracefully`/`_write_stop_account` 抽取）＋keep_service 词表＋`STOP_REASON_TEXT` 词条＋docstring 转正。验证：信号面＋预算截断面用例。
3. **步 2**：`stop_domain_attempts`/`stop_spawned_children`＋三处接线＋`as_json` 字段名。验证：收队面用例。
4. **步 3**：修 2b 死 holder 停服＋`--grace` 缺省调整。验证：死 holder＋预算面用例。
5. **步 4**：恢复面回归＋真机工单（1.95 系：前台 run 发 SIGTERM，看 events/stop_reason/卡口释放；再以 `--grace 1` 复刻半截账形态验证幂等补刀）。

## 11. 风险与留账

- **SIGKILL / 掉电无解**（物理边界）：收敛仍靠租约＋resume 对账；follow 观察者侧修法（1123 分析文档修 1-3）另文处理。
- **Windows 孙进程**：`taskkill /T` 只盖直系，daemonize 孙进程收不到（`domain.py:44-47` 局限照录）——Windows 上档 2 只比现状多盖一层。
- **域 agent 被收队时它自己部署的远端服务（model_service 多机形态）**：本方案只收本地 spawn 记账面；agent 收 TERM 后自行清场（其 lifecycle 有 SIGTERM handler），5s 内清不完被 KILL 的，远端 supervisor 靠**租约到期自行停止**兜底——孤儿窗＝租约余量。1123 版未讨论此面，v2 如实挂账：多机形态的硬停收口完整性依赖租约自停，不在本方案收口面内。
- **script.py 后台 spawner 无记账**（dormant seam，树内无调用方）：复活需配 spawn.json 同款记账，否则不在收队覆盖面。挂账。
- **state.json 双写者**（d4a4b4d progress 账）：SIGKILL 撕裂面照录，fail-soft 不入判据。
- **`--grace` 40s 的体感**：TERM 即时送达、grace 只是等待窗；真机若普遍反馈 40s 过长，可调「③ 停服梯在 stopped 场景用短梯（TERM→10s→KILL）」把总预算压回 ~20s，属参数面调整。

## 12. 对 1123 版的修订记录（调研八项裁断）

| # | 1123 版的问题 | v2 裁断 | 落点 |
|---|---|---|---|
| ① | 线程模型断言错误：`to_thread` 使协调循环在 worker 线程，`install()` 永不生效、主线程装handler反而更糟 | **步 0 主线程化**（cli.py 两行），信号面设计随后原样成立；`install()` 的非主线程防御保留为测试保险 | §3、§8 |
| ② | §5 决策记录（keep_service 不豁免硬停）与实现路径矛盾（豁免对一切 reason 生效） | `_release_service` 豁免词表显式排除 `stopped`，既有 reason 零变化；补用例 | §7、§9 |
| ③ | 时长预算只算了收队 5s vs 10s，漏了编排器自身 30s 停服梯——缺省 `--grace 10` 必产生 SIGKILL 半截账 | 四段有序收口＋预算表；`--grace` 缺省 40s；半截账降级设计（关键账先落＋幂等补刀）照录用例 | §6、§9 |
| ④ | 样例代码把 `_record_stop` 与收队合一个 try，落账炸则收队跳 | 专用 `_stop_gracefully`：四段各自独立 try | §4.2 |
| ⑤ | 逃生门只盖「同信号」；跨信号第二击在 except 块内二次抛 BaseException 冒穿 run()，未定义 | handler 首次触发即双信号还原 `SIG_DFL` | §4.1 |
| ⑥ | 「resume 补刀」依赖 stopped 可续跑，未说破、无用例 | 定为显式契约（§2.2）＋恢复面用例补 stopped 行 | §2、§9 |
| ⑦ | `STOP_REASON_TEXT` 无 stopped 词条，落地后 status/follow 裸出英文 | 落点清单补词条 | §8 |
| ⑧ | 措辞与对外面：「随调用方消亡」不精确；`as_json` 的 `kernel_exits` 字段名未裁 | 措辞修正＋字段改名 `child_exits`（连消费方） | §1、§8 |

1123 版自身判据在 d4a4b4d 上复核结论：破洞描述、消费面在位、退出码口径、follow/stop 接线、kernel_stop/domain 原语引用——全部仍然成立；唯 coordinator.py 行号随 d4a4b4d 漂移（`_record_stop` 1886→1959、`_release_service`/keep_service 1948→2021/2035、`run()` 196→213），本文已按新行号重取。

## 13. 关联文档

- `docs/方案设计/1123/tuner-编排器停机收队统一化方案-1123.md`——v1（本文取代；其 §1/§2/§4 的判据骨架并入本文并刷新行号）
- `临时文件\tuner-follow-zombie-analysis.md`（1123）——observe-only 永不退出的诊断与修 1-3，姊妹篇
- `docs/方案设计/1119/tuner-失败分类与续跑模型-1119.md`——`stopped` 作为人工硬停 reason 的语义出处
- `docs/方案设计/1114/tuner-域插件launch装配生成方案-1114.md`——spawn.json 记账面
