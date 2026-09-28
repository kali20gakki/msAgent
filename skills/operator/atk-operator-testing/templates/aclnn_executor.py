#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模板③b：AscendC/CANN 内置算子的 ATK 双标杆执行器（CPU golden + pyaclnn）。

真机验证（910B3/CANN 9.1.0/ATK v26.7.8）沉淀的模板。陷阱速查对应：
- tiling nullptr：_ACLNN_NULLPTR_INPUT_IDX
- -cp 签名 float/double：_patch_aclnn_input_args → ctypes.c_double
- 双后端输入一致：golden 覆盖 kwargs（固定 seed）
"""

import ctypes

import torch

from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi

# aclnn GetWorkspaceSize 须为 nullptr 的入参下标（对照 test_aclnn_*.cpp 填写）
_ACLNN_NULLPTR_INPUT_IDX = ()


def _cpu_golden(kwargs):
    """TODO: CPU 参考实现（返回与待测输出可比的 tensor/元组）。"""
    raise NotImplementedError


@register("aclnn_golden")  # 与 YAML 的 api_type 一致
class AclnnGoldenApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        # 双后端输入一致：CPU 侧同样使用固定 seed 构造（或与 NPU 共用生成结果）
        pass

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        return _cpu_golden(input_data.kwargs)


@register("aclnn_npu")  # 与 YAML 的 aclnn_api_type 一致
class AclnnNpuApi(AclnnBaseApi):
    def _apply_aclnn_nullptr_inputs(self, input_args):
        from atk.tasks.backends.lib_interface.acl_wrapper import AclTensor
        null_ptr = ctypes.cast(ctypes.c_void_p(None), ctypes.POINTER(AclTensor))
        for idx in _ACLNN_NULLPTR_INPUT_IDX:
            if idx < len(input_args):
                input_args[idx] = null_ptr

    @staticmethod
    def _patch_aclnn_input_args(input_args, kwargs):
        """TODO: -cp 签名校验补丁（如 float 参数需 ctypes.c_double）。"""
        pass

    def init_by_input_data(self, input_data: InputDataset):
        if self.device == "pyaclnn":
            for key, value in list(input_data.kwargs.items()):
                if isinstance(value, torch.Tensor) and not value.is_npu:
                    input_data.kwargs[key] = value.npu()
        input_args, output_packages = super().init_by_input_data(input_data)
        if self.device == "pyaclnn":
            self._apply_aclnn_nullptr_inputs(input_args)
            self._patch_aclnn_input_args(input_args, input_data.kwargs)
            self.input_args = input_args
        return input_args, output_packages

    def __call__(self):
        if self.device == "pyaclnn" and getattr(self, "input_args", None):
            self._apply_aclnn_nullptr_inputs(self.input_args)
            self._patch_aclnn_input_args(self.input_args, getattr(self, "_kwargs", {}))
        return super().__call__()
