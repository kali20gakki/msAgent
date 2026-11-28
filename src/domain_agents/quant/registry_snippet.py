# 加到 src/tuner/domains/registry.py 的 BUILTIN_AGENTS（与 kernel / serving / hyperparam 并列）
#
# 这段不是运行期配置：新架构下「接入＝改代码」，登记表随包走。
# 三个占位符里 {brief} 必含；不要写机器绝对路径。
# 角色 ID 由 entry.py 固定，不在 argv 里写 --role（接入指南第二步）。
# 租约用登记表缺省（14400s 上限 / 3600s 最小可跑窗），不单独写。
import pathlib

SLOT_KEY = "quant"
ENTRY = {
    "entry": "quant-agent",
    "invocation": (
        "{python}", "-m", "domain_agents.quant.entry", "{brief}",
    ),
}

# 装好之后的自检（不跑模型）：
#   python -c "from tuner.domains.registry import builtin_registry; \
#              r = builtin_registry(); print(r.slots_in_order(), r.entry_for('quant'))"
# 期望：('kernel', 'serving', 'quant', 'hyperparam') 且 entry_for('quant').entry == 'quant-agent'


def as_source() -> str:
    """出：可直接粘进 BUILTIN_AGENTS 的源码片段（便于人工改）。"""
    return (
        '    "quant": {\n'
        '        "entry": "quant-agent",\n'
        '        "invocation": (\n'
        '            PYTHON_PLACEHOLDER,\n'
        '            "-m",\n'
        '            "domain_agents.quant.entry",\n'
        '            BRIEF_PLACEHOLDER,\n'
        '        ),\n'
        '    },\n'
    )


if __name__ == "__main__":
    print(as_source())
    print("# 参考文件：", pathlib.Path(__file__).name)
