#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模板②b：Triton kernel 的 ATK 自定义执行方式。

要点（陷阱速查对应）：
- JIT 编译与张量搬运放 init_by_input_data（ATK 语义：该阶段不计入 e2e 性能耗时）
- CPU 标杆 = torch 等价参考实现；NPU 待测 = triton kernel（经 torch_npu 运行）
- grid/meta 等跨参依赖由 generate_plugin.py 在用例生成期修正，executor 只做执行
"""

import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


def _triton_kernel_call(kwargs):
    """TODO: 替换为真实调用——from <vllm_ascend 模块> import kernel; kernel[grid](...)"""
    raise NotImplementedError


def _cpu_reference(kwargs):
    """TODO: CPU 参考实现（与 vllm 语义一致；无法逐字对齐时在报告中注明差异）"""
    raise NotImplementedError


@register("triton_kernel")  # 与 YAML 的 api_type 一致
class TritonKernelApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        # JIT 预热/上卡：不计时阶段完成，避免首轮编译污染性能数字
        if self.device == "npu":
            for key, value in list(input_data.kwargs.items()):
                if isinstance(value, torch.Tensor) and not value.is_npu:
                    input_data.kwargs[key] = value.npu()
            _triton_kernel_call(input_data.kwargs)  # 预热一次（触发 JIT）

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if not with_output:
            _triton_kernel_call(input_data.kwargs)
            return None
        if self.device == "npu":
            return _triton_kernel_call(input_data.kwargs)
        return _cpu_reference(input_data.kwargs)
