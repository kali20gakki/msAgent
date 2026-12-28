"""度量口径锁：哪些基准参数构成「口径」，以及如何从已解析配置构造它。

构造有**三个消费方**，故不能住在任何一个里：基线摘要（baseline.json 的
``bench_lock``——收益与口径比对的参照）、轮次摘要（round-N.json 的 ``bench_lock``
——EV-1 的比对对象）、冻结输入（刀③：全新轮的首个摘要规划 tick 时 round-N.json
尚不存在——它由 ``report.round_summary`` 自己写出——冻结侧从同一份 resolved 现算
同一把锁，让口径比对在派发时就能真比，而不是拿「文件还没有」当作「判了不可比」）。
此前构造住在 executors/report.py，谓词层要用就得反向 import 执行器——方向不对，
故连同键名清单一起搬进 state 层，两侧同源引用，一处改两处同变。
"""

from __future__ import annotations

from typing import Any

__all__ = ["BENCH_LOCK_KEYS", "CALIBER_KEYS", "build_bench_lock"]

# 构成度量口径的基准参数。这些值一旦变化，各轮数字即不再可比，故锁定后随基线存档，
# 每轮复测前与之比对。
BENCH_LOCK_KEYS = (
    "model_name",
    "model_path",
    "input_len",
    "output_len",
    "num_prompts",
    "batch_size",
    "request_rate",
    "temperature",
    "seed",
    "max_out_len",
    "model_task",
)

# 决定吞吐可比性的字段：缺任一项，改了它都会使两轮数字不可比而门禁看不出来。
# 真机实测暴露：此前 bench_lock 只含模型标识，batch_size 由 4 改 16 吞吐天差地别
# 而 EV-1 照样放行——门禁守不住它要守的东西。
CALIBER_KEYS = ("num_prompts", "batch_size", "input_len", "output_len")


def build_bench_lock(resolved: dict[str, Any]) -> dict[str, Any]:
    """入：``resolved`` 已解析配置。出：度量口径锁定字典。

    压测口径在 ``aisbench_args["perf"]`` 嵌套段内，模型标识在其顶层，故两处都要
    取——只看顶层会只锁到模型名与路径，压测参数一个都进不来。这与
    ``benchmark._aisbench_args`` 是同一处结构，此前只修了那一处。
    """
    args = resolved.get("aisbench_args")
    if not isinstance(args, dict):
        return {}
    merged: dict[str, Any] = {}
    nested = args.get("perf")
    if isinstance(nested, dict):
        merged.update(nested)
    merged.update({k: v for k, v in args.items() if k != "perf"})
    lock = {key: merged[key] for key in BENCH_LOCK_KEYS if key in merged}
    # 指标名一并锁定：换了统计指标，数值本身就不是同一个量
    lock["metric"] = "output_throughput"
    return lock
