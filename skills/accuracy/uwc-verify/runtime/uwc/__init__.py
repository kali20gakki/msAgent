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

"""UWC runtime: collectors and offline comparators for veRL weight consistency.

This package is copied into ``<verl>/verl/utils/uwc`` by ``uwc-verify prepare``
so that veRL can import it as ``verl.utils.uwc``.  It is intentionally
dependency-light: importing the package must not import torch, verl or vLLM.
"""

__version__ = "1.0.0"
RUNTIME_MARKER = "uwc-skill-runtime"
