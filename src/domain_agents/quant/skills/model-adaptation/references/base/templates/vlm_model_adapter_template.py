# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

#!/usr/bin/env python
# -*- coding: UTF-8 -*-

"""
多模态理解模型（VLM）适配器模板（BASE 阶段）。

本模板仅创建适配器外壳：继承 VLMBaseModelAdapter + ModelInfoInterface，
实现模型信息接口（get_model_type / get_model_pedigree），确保适配器可被
PluginModelFactory 实例化。

ModelSlimPipelineInterfaceV1（5 个量化管线方法）在 CALIB 阶段实现，
详见 references/calib/pipeline-interface-guide.md。
"""

from pathlib import Path

from msmodelslim.app.naive_quantization.model_info_interface import ModelInfoInterface
from msmodelslim.model.common.vlm_base import VLMBaseModelAdapter
from msmodelslim.utils.logging import logger_setter


@logger_setter()
class MyVLMModelAdapter(
    VLMBaseModelAdapter,
    ModelInfoInterface,
):
    """VLM 基础模板（BASE 阶段外壳）。"""

    def __init__(self, model_type: str, model_path: Path, trust_remote_code: bool = False):
        self._processor = None
        super().__init__(model_type, model_path, trust_remote_code)

    # ==================== ModelInfoInterface ====================
    def get_model_pedigree(self) -> str:
        return "my_vlm"

    def get_model_type(self) -> str:
        return self.model_type
