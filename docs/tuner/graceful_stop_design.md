# 编排器停机收队统一化方案（SIGTERM 落账 + 子进程统一收队）

状态：已实现。本文描述编排器收到停机信号（`tuner stop` / Ctrl+C）时的落账与子进程收队机制；使用方法见 `tuner stop`/`tuner run`/`tuner follow` 的 `--help`。（1209 补记：run/resume **缺省已 detached**——`--foreground` 才是前台；本文中「前台 run/resume」字样指 `--foreground` 形态。）

## 1. 设计结论

编排器一律不负责「自己退出时连带杀光子进程」——子进程故意脱管、按租约与自停预算收敛、崩溃恢复优先，这是贯穿全系统的既定设计，本方案不改变它。本方案要解决的是另一件事：**人明确要求停止（`tuner stop` 或前台 Ctrl+C）时，编排器要把账记全，并把它自己起出去、还没执行完的子进程收干净**——此前这条路径要么不存在（信号直接打死进程、零记账），要么只覆盖 kernel 一种插件。

落地后，一次人工硬停做四件事，按固定顺序、各自独立失败不互相拖累：

1. 记账——事件流写 `run_stopped(reason=stopped)`，数据库写 `stop_reason=stopped`；
2. 收队——起出去的域/kernel 插件子进程，核对归属后用进程组信号收掉；
3. 停服——vLLM 等本地服务按停服梯释放，连带卡和端口；
4. 放租约——资源记账清空。

这个流程可以被 SIGKILL 从任意一段截断（比如强行 `kill -9` 编排器本身）；截断时已经走完的段落留在账上，没走完的由下一次 `tuner stop` 或 `resume` 的校准环节补上——不需要全有全无。

## 2. 子进程与编排器的退出行为

子进程侧（全部起法都是故意脱管：无 PDEATHSIG、无 Job Object、无 atexit 钩子）：

| 子进程 | 起法 | 记账 | 正常收敛方式 |
|---|---|---|---|
| 域/kernel 插件 | `executors/domain.py:477-478`（`start_new_session`/`DETACHED_PROCESS`） | `domains/<slot>/cM-rN/spawn.json`（pid/reap_mark/deadline） | 自停预算 env（`domain.py:18` `TUNER_DOMAIN_E2E_TIMEOUT_S`）＋ resume 之后 `collect` 跑超时梯（`domain.py:1331-1338`） |
| vLLM 服务 | `resources/service.py:143-151` | `baseline/serve.pid` ＋ lease | 停泊/收口时 `_release_service`（`coordinator.py:2021`）走停服梯释放 |
| 同步脚本/探针 | `subprocess.run` 带 timeout | — | 随调用方退出；POSIX 下父死后 reparent 到 init，活到自身 timeout 自灭 |

编排器自己的三条退出路径：

| 退出路径 | 行为 |
|---|---|
| 正常终态 / `crashed` | `_record_stop`（`coordinator.py:1959`）落账＋停服＋放租约；在飞的域/kernel 插件子进程不动（见 §3 不变式 2） |
| 人工硬停（Ctrl+C 或 `tuner stop`，SIGTERM/SIGINT） | `graceful_stop` 捕获信号，协调器走 `_stop_gracefully` 收口——落账＋统一收队＋停服＋放租约（见 §4/§5） |
| SIGKILL / 掉电 | 物理边界，不在本方案覆盖范围（见 §9） |

## 3. 设计不变式

1. **脱管与崩溃恢复保持原样**。spawn.json 仍是跨重启挂钩；不做「父退子随灭」，只在人明确要求停（stopped）时把收尾做完。
2. **停泊不清场**。`paused`/`blocked`/`budget_exhausted`/`crashed` 一律不扫子进程——resume 接管在飞子进程依赖 spawn 崩溃恢复闸与 `still_running` 复用（`domain.py:563-573`/`687-709`），收掉它们等于把 resume 的续跑能力废掉。**只有 `stopped`（人已表态硬停）才收队**。`stopped` 与它们同属可 resume 的停泊语义、不触发 auto-retire（`_record_stop` 只对 `closed` 触发 `_auto_retire_on_close`，`coordinator.py:1990`）——resume 对 stopped 无额外门槛（只拒 retired、blocked 需 `--unblock`），上一轮被杀掉的子进程在下一次 `collect` 里按「无卷退出」走正规重试路径，不是死锁。
3. **平台不对称如实记录**。POSIX 有温和信号；Windows 对非子进程只有 `TerminateProcess`（`process.py:242-259`）——Windows 上「信号落账」不生效，但「CLI 侧统一收队」照常跑（走 `taskkill /T`）。
4. **fail-soft 且分段**。落账/收队/停服/租约各自独立 try，一段失败不拦后面的；对死 pid 幂等、重复调用幂等；单工作区失败不拦其余工作区。
5. **第二次信号＝强杀逃生门**。收尾过程中再收到一次信号（无论 SIGTERM 还是 SIGINT）立刻硬死，不让人被困在收尾流程里。
6. **停机序列自身有界**。四段收口按固定次序＋各自的时间预算执行，`stop --grace` 的缺省值要覆盖这个预算；被 SIGKILL 截断时按「关键账已先落」的原则降级（见 §6）。

## 4. 前置条件：run/resume 跑在主线程

Python 的 `signal.signal` 只能在主线程注册。`tuner run`/`tuner resume` 的协调循环必须在主线程同步执行，信号处理才装得上——`cli.py:335/339` 的分派直接调用 `_run`/`_resume`，不经 `asyncio.to_thread`。

这不影响并发：agent 调起是各自的 `asyncio.run`（`domains/sdk_entry.py:174`），不依赖 CLI 层的事件循环；`follow`/`status`/`stop` 等子命令本来就是同步直调。代价是事件循环在整个 run 期间被阻塞，这与 `follow` 现有形态同级，不是新增限制。

`graceful_stop.install()` 在非主线程调用会返回 `False`（行为退回「不装信号、照常跑」），这是给测试环境或异常调用路径的保险，生产路径下恒在主线程。

## 5. 信号面：StopRequested 与收口

### 5.1 机制

`src/tuner/graceful_stop.py`：

```python
class StopRequested(BaseException):
    """停机请求（信号面抛出）。BaseException——不许被任务层 except Exception 吞掉。"""

_previous: dict[int, Any] = {}

def install() -> bool:
    """POSIX 注册 SIGTERM/SIGINT → raise StopRequested；非主线程/Windows 返回 False。"""
    if os.name == "nt":
        return False
    def _raise(_signum, _frame):
        # 逃生门：首次触发即把两个信号都还原 SIG_DFL——任意第二击＝硬死
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, signal.SIG_DFL)
        raise StopRequested(_signum)
    for signum in (signal.SIGTERM, signal.SIGINT):
        _previous[signum] = signal.signal(signum, _raise)
    return True

def uninstall() -> None:
    """还原先前 handler（follow 同款纪律，cli.py:1205）。"""
```

抛异常而不是置标志位：tick 可能跑几分钟到几小时（`coordinator.py:284`），置标志位要等到 tick 边界才生效，而硬停的意义就是等不及。抛异常经 PEP 475 直接打断主线程阻塞中的系统调用，真机实测百毫秒级响应。

### 5.2 协调器收口

```python
# coordinator.py，_record_stop 旁
def _stop_gracefully(self, detail: str) -> None:
    """stopped 专用收口：关键账最先落，花钱的最先杀，慢的最后等。"""
    try:    self._write_stop_account("stopped", detail)      # ① 亚秒（§6）
    except Exception: pass
    try:    self._sweep_spawned_children(source="sigterm")   # ② ≤7s（§7）
    except Exception: pass
    try:    self._release_service("stopped")                 # ③ ≤31s（§8）
    except Exception: pass
    try:    self.resources.release_all()                     # ④ 亚秒
    except Exception: pass

def _write_stop_account(self, reason, detail) -> None:
    """记账三件套：run_stopped 事件＋stop_reason＋finalize_usage。
    _record_stop 的既有路径也调它，行为零变化。"""
```

```python
def run(self, *, max_ticks=None, deadline=None) -> RunOutcome:
    from tuner import graceful_stop
    installed = graceful_stop.install()
    try:
        return self._run_loop(max_ticks=max_ticks, deadline=deadline)
    except StopRequested as sig:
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

四段各自独立 `try`：落账失败不能连累收队，落账本身也不该把 30 秒的停服梯排在收队前面——收队要趁早（人已经等着收回现场）。

`process.py:218` 的注释口径：「SIGTERM 触发协调器 StopRequested 落账停机；Windows 对非子进程无温和信号，仍走 TerminateProcess」。

## 6. 统一收队：kernel 的待遇推广到全部域

收队函数挂在 `kernel_stop.py`：

- `stop_domain_attempts`：glob `domains/*/c*-r*/spawn.json`，逐条核对归属后收队；
- `stop_kernel_attempts`：kernel 槽位走既有的 exit-protocol 逻辑（账面更细，涉及 agent 的交卷状态）；
- `stop_spawned_children`：统一入口＝以上两者之和，CLI 与协调器都只调它。

121 修复起两段梯在进程收割（TERM→宽限→KILL→`reap_by_mark`）之后同趟调
`cleanup_workspace` 停工作区注册表（`evidence/model-service`）里的**远端服务**
（`stop_workspace_services`）：域 agent 常规交卷由 collect 停服务，被杀/崩的
agent 服务成遗孤——「进程死了、服务还活着」正是收口后卡不释放的形态。回执落
报告的 `services` 键；无注册表不产回执（空账面不进报告），停服失败只留痕不炸梯。

归属复核（防止 PID 被系统回收后误杀无关进程）：POSIX 比对 `environ[REAP_MARK]` ＋ `getpgid(pid)==pid`；Windows 比对 `started_epoch` ＋ `GetProcessTimes`（`kernel_stop.py:23-41/44-59`）。杀法：`_terminate_spawned`（TERM 进程组）→ 5 秒宽限 → `_final_kill_spawned`（KILL 进程组，`domain.py:526-539`）；无论杀没杀都跑 `reap_by_mark` 收割插件自己 daemonize 出去的孙进程。宽限选 5 秒而不是 `collect` 侧沿用的 `KILL_GRACE_S=60`——60 秒是给「结论已经出来、就等它慢慢收尾」的场景用的；硬停时人已经表态了，5 秒够正常插件退场。

接线三处：`cli.py:909`（`tuner stop` 死 holder 分支）、`cli.py:931`（活 holder 分支）、`cli.py:1213`（`tuner follow` 的 Ctrl+C 转发之后）。活 holder 分支下，编排器自己已经在信号处理里收过一轮队，CLI 侧的调用是幂等复核（应对 SIGKILL 截断或 Windows 无温和信号的情况）。

### 人工硬停不占发车预算

「一个域轮最多发 2 次车」的预算（`MAX_DOMAIN_SPAWN_ATTEMPTS`）是为「同一失败模式反复烧 agent 会话」设计的故障护栏。人工停＋人工续跑是所有者的操作，不是失败模式——不占这个预算：

- **来源标记**：收队动过手会留证据——kernel 工作区写退出报告时带 `stop_source`；非 kernel 域动手终止前落 `stopped-by.json`（source/reap_mark/ts）。都按本次发车的 `reap_mark`/`attempt_id` 锚定，重试换号后旧证据自然失配。
- **判定的取数面**（三源合一）：`collect` 的失败指标带 `stopped_by_human`（collect 执行完的形态）；编排器死在 collect 执行中途时（stop 的信号常落在它 60 秒的有界等待里，该行由 resume 校准裸标、无指标），`_domain_freeze` 退读盘上证据。
- **预算退款**：`_retry_or_fail` 按「发车数 − 人工死退款」计预算——发车号照常单调递增（行过滤/归档依赖），人工死在重试迁移时落退款账（`human_stopped_deaths`）；当笔人工死直通重试（兜住退款落账前的时序）。**真实失败仍共享既有的 2 次上限**——豁免的只有人工来源的死亡。
- **同死因不判人工类**：`kernel_human_required` 对带 `stop_source` 的死亡直接豁免——两次 stop 的退出报告逐键一致是必然的，拿它叫人等于让人解释自己按的停机键。
- **熔断账豁免**：`_repeated_failures` 过滤带 `stopped_by_human` 的失败行——反复手动停不被 L4 当成「同一种失败烧三次」。

### closed 收口扫荡与单驱动铁律（121 修复，2026-11-26）

baseline 后卡不释放的定位定谳（见 `临时文件/baseline后卡不释放问题/定位结论与修复方案.md`）把本方案的两处「够不着」补上了：

**closed 收口扫荡（刀 1）**：`_record_stop("closed")` 在 `_release_service`（只停脊柱基线管家）之外追加统一收队调用（`source="run_closed"`）——域 agent 自起的部署记在**各自工作区**的注册表里，脊柱自家服务账天然够不着（实锤形态：收口 22 秒后 kernel agent 起自己的 PD 部署占满 16 卡）。分层口径：closed 全清；`blocked`/`paused`/`budget_exhausted`/`stalled`/`crashed` 停泊不清场（resume 接管在飞子进程的不变式不变）；stopped 由 `_stop_gracefully` 既有路径覆盖、经梯内停服升级自动获得远端清理。fail-soft：扫荡失败落 `children_sweep_failed` 事件不拦收口。收口前置退场窗（刀 4a）：CLOSE 分支先 `_await_agent_retreat_on_close`——`live_spawned_children` 清点（只看不动手，归属复核与梯同尺），1s 步进有界窗（`CLOSE_AGENT_GRACE_S`=40s，与 `--grace` 停机预算同源，参数键 `close_agent_grace_s` 可覆写），窗尽走扫荡强收；事实落 `agent_retreat_window` 事件，无活 agent 零成本。collect 的 kernel supervised 失败出口（agent 被杀/崩走的那条）同步补 `_stop_domain_services` 清理——回执制 fail-soft，清理失败不吞 kernel 失败本体。

**单驱动铁律（刀 2）**：前台 run/resume 此前不落 `run.pid`、探活守卫只在 `--detach` 分支——人工连发两次 resume 即两个脊柱驱动同一 run（双派发、在途误判、双收口，121 的直接推手）。三层闭合：① 驱动席位锁 `run.driver.lock`（非阻塞 OS 文件锁，进程死含 SIGKILL 自动释放）——锁是互斥本体，探活是咨询面（覆盖写有竞窗）；② `register_driver` 前台自登记（stop/status/后继 resume 的可见面），锁内登记避免交错写账；③ 探活守卫提到 detach 分支外、豁免自己（detach 子进程回前台路径时 `run.pid` 已是自己的 pid）。判定面防御纵深：`_collect_outcome_of`/`_spawn_outcome_of` 对 queued/running 在途行返回 None（此前在途 collect 行落 `missing` 失败形态，活执行被判无卷退出）；`_queued_count` 计 queued+running（在途去重对执行中任务生效）；spawn 互斥锁＋判活守卫推广到全部域槽位（此前只给 kernel 入口，域槽发车交错覆写 spawn 记账）。

**busy 可见化（刀 3）与 brief 诚实（刀 4b）**：多目标部署探针的卡忙出口补 `gpus_busy_at_handoff` metrics——机器层的 `SPAWN_BUSY_REFUSED`→BLOCKED（可解除）此前因无 metrics 从不触发、busy 形态落普通失败重派三连撞熔断；`resource_grant.ownership` 文字钉改事实口径（「发车时刻卡面已验零；上一域 agent 可能仍在退场，撞忙按 gpus_busy_at_handoff 上报」），不再承诺「卡面独占」。

## 7. 停机序列的时间预算

四段收口与 `terminate_run`（`process.py:210`：SIGTERM → 轮询 `grace_seconds` → SIGKILL）窗口的关系：

| 段 | 内容 | 预算 |
|---|---|---|
| ① 记账 | `run_stopped` 事件＋`stop_reason`＋`finalize_usage`（stopped 映射为 `cancelled`） | 亚秒 |
| ② 收队 | TERM 全员 → 5s → KILL 全员 → `reap_by_mark` | ≤7s |
| ③ 停服 | `manager.stop()`：组 TERM → 30s（`GRACEFUL_STOP_TIMEOUT_SEC`，`service.py:31`）→ KILL | ≤31s |
| ④ 租约 | `release_all` | 亚秒 |

总上界约 39 秒。`tuner stop --grace` 缺省值设为 **40 秒**（`cli.py:320`），覆盖这个预算。TERM 信号第一时间就发出去了，`--grace` 只决定「等多久才升级成 SIGKILL」，不影响响应速度；真机实测带真实 vLLM 服务的完整收口耗时约 31 秒，与预算表吻合。要快的人可以显式传小值，比如 `--grace 5`。

被 SIGKILL 截断时的降级路径：① 已经最先落，事件与 `stop_reason` 任何形态下都保得住；② 被打断的收队由下一次 `stop`/`resume` 补刀；③ 没停完的孤儿服务由 §8 的孤儿服清理补刀；④ 没放的租约由 resume 的校准环节清。

## 8. 孤儿服务清理与 keep_service_on_stop

`tuner stop` 的死 holder 分支（编排器已经不在，只剩残留现场）补一步：`baseline/serve.pid` 还活着的话，走 `ServiceManager.stop()` 停服并释放卡和端口（`cli.py:908-915`）。

`keep_service_on_stop` 这个开关的本意是「停泊之后还想连着服务排查现场」，对 `blocked`/`budget_exhausted`/`paused`/`crashed` 都生效；但 `tuner stop` 是人明确说「拆」，两者不是一回事，所以这个开关**不对 `stopped` 生效**：

```python
# coordinator.py:2035
if self.params.get("keep_service_on_stop") and reason != "stopped":
    return
```

死 holder 分支的孤儿服清理同样不认这个开关。

## 9. 边界与已知限制

- **SIGKILL / 掉电**：物理边界，进程来不及执行任何代码，收敛只能靠租约与 resume 校准环节兜底，本方案不覆盖。
- **Windows 上的孙进程**：`taskkill /T` 只能盖住直系子进程，插件自己 daemonize 出去的孙进程收不到——Windows 上的收队比现状多盖一层，但不承诺全收。
- **域 agent 在远端机器部署的服务**（多机形态）：121 修复起收队梯经工作区注册表（`cleanup_workspace`，ssh/docker 远端感知）停这类服务——覆盖 stopped/closed 语义与 collect 的 kernel 失败出口；停泊/崩溃路径仍依赖 agent 自己收到信号后清场（其生命周期管理已装 SIGTERM handler），清不完的部分靠远端的租约到期自行停止兜底。
- **`tuner follow --observe-only` 的观察者退出**：这是一个独立的问题（纯观察模式下 Ctrl+C 只退出观察视图，不影响被观察的 run），不在本方案范围内，另案跟踪。
- **state.json 的双写者**：run 根目录的 `state.json` 同时被进度账本与 Workflow 快照以读改写方式更新，SIGKILL 截断时存在撕裂窗口；进度账本身是展示面、fail-soft、不进判定依据，这个窗口不改变上面的降级结论。
- **`--grace` 40 秒的体感**：如果真机使用中普遍反馈这个等待太长，可以考虑让停服梯在硬停场景下走更短的超时（比如 10 秒）把总预算压到 20 秒左右，这是参数调整，不影响整体设计。

## 10. 改动涉及的文件

| 文件 | 内容 |
|---|---|
| `src/tuner/cli.py` | run/resume 主线程直调；stop 三处接线换统一收队入口；`--grace` 缺省值；`STOP_REASON_TEXT` 词条；死 holder 分支补停孤儿服；121：驱动席位接线（`_acquire_driver_seat`）＋探活守卫提到 detach 分支外 |
| `src/tuner/graceful_stop.py` | `StopRequested`／`install`／`uninstall` |
| `src/tuner/coordinator.py` | `run()` 收口；`_stop_gracefully`／`_write_stop_account`／`_sweep_spawned_children`；`_release_service` 的豁免判定；121：`_record_stop` 的 closed 扫荡、`_await_agent_retreat_on_close` 退场窗、`_queued_count` 计 running |
| `src/tuner/kernel_stop.py` | `stop_domain_attempts`／`stop_spawned_children`；121：梯内 `stop_workspace_services` 远端停服、`live_spawned_children` 清点面 |
| `src/tuner/process.py` | `terminate_run` 文档口径；121：驱动席位（`DRIVER_LOCK_NAME`／`another_driver_alive`／`register_driver`） |
| `src/tuner/executors/domain.py` | 121：collect 的 kernel supervised 失败出口清理（`_stop_domain_services`）、spawn 互斥全槽位、busy 探针 metrics |
| `src/tuner/phases/domain_machine.py` | 121：`_collect_outcome_of`／`_spawn_outcome_of` 在途分支 |
| `src/tuner/domains/brief.py` | 121：`_OWNERSHIP_TERMS` 事实口径 |
| 测试 | `tests/tuner/test_graceful_stop.py`、`tests/tuner/test_domain_stop.py`、`tests/tuner/test_domain_spawn_collect.py`、`tests/tuner/test_domain_machine.py`、`tests/tuner/test_coordinator.py` |

`tuner stop --json` 的输出字段 `kernel_exits` 随统一入口改名为 `child_exits`，补一个 `service_stopped` 布尔键。停泊类（`paused`/`blocked`/`budget_exhausted`/`crashed`）路径零改动；`closed` 收口自 121 修复起追加全域工作区扫荡（见 §6 末节）。

## 11. 测试覆盖

**信号与落账：**

| 场景 | 期望 |
|---|---|
| 前台/detached run 收到 SIGTERM | `run_stopped(stopped)`、`stop_reason=stopped`、收队、停服、放租约；退出码 1 |
| SIGTERM 落在 tick 内的长 `subprocess.run` 执行期间 | PEP 475 秒级中断，落账不丢 |
| 收尾中再收到一次信号（同信号或跨信号） | 立即硬死（逃生门） |
| `SystemExit` | 裸退，不落账 |
| Windows 上 `tuner stop` | `TerminateProcess` 照旧；CLI 侧统一收队＋停孤儿服照跑 |
| 非主线程调用 `install()` | 返回 `False`，行为退回现状 |

**收队：**

| 场景 | 期望 |
|---|---|
| stopped ＋ 活着的非 kernel 域子进程（spawn.json 匹配） | TERM 组 → 5s → KILL 组 → `reap_by_mark` |
| stopped ＋ 主 pid 已死但有 daemonize 孙进程在场 | `reap_by_mark` 收割，不误杀 |
| 陈旧 spawn.json 的 pid 被无关进程复用 | 归属复核拒杀 |
| `paused`/`blocked`/`budget_exhausted`/`crashed` | 子进程一律不动 |
| `closed` 正常收口（121 起） | 全域工作区扫荡：活 pid 收队＋工作区注册表远端服务停服，`children_swept(source=run_closed)` 落事件；扫荡失败不拦收口（`children_sweep_failed`） |
| `closed` ＋ 活域 agent 在退场 | 先退场窗（≤`CLOSE_AGENT_GRACE_S`，`agent_retreat_window` 事件），窗尽扫荡强收 |
| `tuner stop` 连续两次 | 第二次全是空操作 |
| 死 holder stop ＋ 活着的 vLLM | 服务停、端口释放 |
| `keep_service_on_stop=true` ＋ stopped | 服务仍被停（不豁免） |

**预算与截断：**

| 场景 | 期望 |
|---|---|
| `stop --grace 1`（强制截断） | `run_stopped`＋`stop_reason` 已落；服务/子进程遗留由下一次 resume 校准或 stop 补刀 |
| `stop --grace 40`（缺省值） | 四段全部在预算内完成，不触发 SIGKILL |

**恢复面（防回归）：**

| 场景 | 期望 |
|---|---|
| paused 带在飞子进程 → resume | 子进程仍在，collect 继续收账 |
| crashed → resume | 在飞子进程被接管 |
| stopped → resume | 可续；上一轮被收队的遗留由 collect 的正规重试路径补上 |

## 12. 关联文档

- `docs/tuner/round_budget_design.md` —— `finalize_usage` 的 `stopped→cancelled` 映射所在的预算收账设计
- `docs/tuner/domain_plugin_guide.md` —— spawn.json 记账面与域插件接入约定
