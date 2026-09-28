#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模板：ATK 参数约束插件（generate）——处理跨参数依赖。

适用：dim 必须落在 input rank 内、weight 维度与 hidden 联动、grid 按 shape 推导等。
注册名与 YAML 的 generate 字段一致；完整接口说明见
references/自定义参数约束.md（实现前必须完整阅读）。
"""

from atk.case_generator.generator.generate_types import GENERATOR_REGISTRY
from atk.case_generator.generator.base_generator import CaseGenerator
from atk.configs.case_config import CaseConfig


@GENERATOR_REGISTRY.register()
class TargetOpGenerator(CaseGenerator):  # TODO: 类名按算子命名
    def after_case_config(self, case_config: CaseConfig) -> CaseConfig:
        # TODO: 修正依赖，示例：dim 收敛到 input 维度内
        # inputs = case_config.inputs
        # rank = len(inputs[0].shape)
        # inputs[1].value = min(inputs[1].value, rank - 1)
        return case_config
