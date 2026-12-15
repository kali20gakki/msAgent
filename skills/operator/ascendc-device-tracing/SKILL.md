---
name: ascendc-device-tracing
description: 为昇腾 Ascend C 算子工程或推理框架接入设备阶段 tracing，完成源码修改、构建、安装、上板运行和解析，生成 AIC/AIV 阶段的 Perfetto / Chrome Trace JSON。也可单独重导出已有设备阶段原始记录。
---

# 昇腾设备阶段 Tracing

用户要求接入并采集时，默认用目标工程自己的入口完成修改、构建、安装或部署、上板运行、解析和验收。执行环境具备条件时直接完成各环节。用户只需要补丁或离线解析时，按其指定范围执行。

## 定位实际执行链

1. 从测试、请求或 worker 找到目标算子的实际后端、workspace 计算和分配、kernel 入口以及提交使用的设备和 stream。检查芯片、CANN、运行模式、动态 shape 选路及当前加载的算子产物。根据用户要观察的阶段，从同一条执行路径选出具体打点位置。
2. 按 [算子接入](references/operator.md) 使用随 Skill 提供的布局、探针和启动器。已有 `point_map.json` 和 `*.bin` 时，可直接走离线导出。
3. 已有匹配版本的设备阶段 tracing 时，只核对构建和采集路径，按需增补打点。首次接入时，按算子接入参考同步修改 Host tiling、设备探针和构建开关。若同一算子的不同 tiling key 使用不同 workspace 或 kernel 路径，只为确认可采集的路径接入并明确覆盖范围。
4. PyTorch 扩展、独立 C++ 启动器、推理 worker 和图回放按 [Host 采集适配](references/host-capture.md) 接入实际 launch 与释放路径。只有 Python 包装层且无法获得设备 kernel 源码或匹配的已插桩产物时，说明缺少的接入点。

## 构建、安装、运行与解析

1. **构建。** 用目标工程现有用例建立正确性基线。增量接入后，核对关闭 tracing 时的 workspace 大小和编译行为，再构建开启 tracing 的配套 Host/kernel 与扩展。
2. **安装或部署。** 按 [算子接入](references/operator.md#安装构建产物并确认生效) 在待测环境安装新 OPP、扩展、wheel 或共享库，按项目实际产物选择。支持直跑构建产物时，显式指向本次生成的文件。确认实际执行 kernel 的进程加载了本次产物。
3. **上板运行。** 按 [采集与导出](references/collection.md) 用同一条实际调用路径先跑最小上板用例，再按需扩展到框架 worker、多次 launch 或多 rank。根据预热次数、设备和入口过滤设置采集范围，沿用工程的正确性检查。
4. **解析和验收。** 导出真实 `trace.json`，保留原始记录和标签映射。用 `scripts/check_trace.py` 检查目标算子和指定阶段，再核对实际 launch、设备、核类型及诊断信息。

交付工程改动或补丁、本次构建和安装的产物及位置、可重跑的构建/安装/采集命令、`trace.json` 和原始记录目录。记录执行模式、芯片/CANN、打点名称和每一环节的验证状态。缺少设备或依赖时，完成环境允许的环节并指出具体阻塞。离线重导出注明原始记录来源。
