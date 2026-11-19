---
name: vllm-model-service
description: 解析 vLLM-Ascend 模型运行配置，启动、检查和停止本次隔离模型服务。用于模型基线、profiling 或候选回灌前的服务准备与切换。
---

# 模型环境与服务管理

输入：完整 launch argv/env、模型身份与版本、授权卡/端口、工作区、启动超时、源码/安装路径和恢复实现。输出：实际命令、环境差异、版本、源码/载体指纹、PID/PGID、端口、日志与就绪证据。基线测量、profiling 和优化循环由调用角色组织。

## 配置与预检

冻结 brief 的 launch/recipe_ref 优先。只读其配置和量具，不能自动换卡/端口或修改 workload。独立任务仅有 YAML 时使用本技能模板与解析器：

```bash
python <skill_dir>/scripts/resolve_e2e_config.py --config <config.yaml> --output <workspace>/resolved.json
```

模板：[e2e_config.example.yaml](assets/e2e_config.example.yaml)。解析会探测设备且支持 auto；租借任务不重新运行 auto，用已授予设备和完整 launch。解析成功不代表依赖、源码和模型就绪。

核对模型/tokenizer 路径、vLLM/vllm-ascend/torch_npu/CANN 版本、实际 import/install 路径、可见卡、空闲显存、端口归属、可读写路径和隔离加载方式。AISBench 依赖另读已装载的 aisbench-model-benchmark，不在本技能安装/替换测量工具。

profiling 需要在起服时启用本版本支持的配置；先 `vllm serve --help` 核对，常见 `--profiler-config '{"profiler":"torch","torch_profiler_dir":"<workspace>/profile"}'`。使用 torch_npu 的独立环境完成后续离线解析。启动配置改变时，记录双侧等价性与指纹，不能在候选侧独加影响性能的选项后直接比较。

## 拉起与就绪

1. 从完整 argv/env 启动本次独立进程组，stdout/stderr 写工作区；Linux 可用 setsid/nohup，记录真正 PGID 与 PID、启动时间和所有权。不可只拼模型名而丢掉并行、端口、served-model-name 等旗标。
2. 在输入规定超时内轮询 `/v1/models`，检查返回模型名与端口；检查启动日志和一次真实请求。模型冷加载可能数分钟，不能用固定短等待冒充就绪。
3. 核对 Python import、隔离包/动态库/候选载体与 cache 路径，确认测的是指定实现；服务活着不等于修改已生效。
4. 保存 `service.json`（本地操作记录，非框架 service_lease）和日志，记录模型、argv/env、PID/PGID、端口、设备、版本、实现 hash、启动/就绪时间、停止方法。

## 切换与清场

切换 original/model_best/candidate 时：停止并等待本次进程组 → 确认端口和设备释放 → 切换明确载体/加载路径/cache → 按原口径启动 → 重新核对加载和请求。不复用上一实现的活服务测下一实现。

先核 PID/PGID、启动时间和命令归属，再向本次进程组 TERM，限时后精确 KILL 并等待。禁止 pkill -f/进程名扫杀；禁止占用他人的卡或服务。只在自身工作区记服务账，不写框架 baseline/serve.pid、service_lease.json。

环境/显存/端口冲突要保留日志及归属信息；租借任务不能自动选择另一组未授权资源。不在运行中升级栈或全局安装，确需额外能力交给调用角色判断授权/缺料。
