# Host 采集适配

## PyTorch 扩展

通过实际 launch 调用定位 query workspace、设备分配及 stream。在成功提交后，把覆盖实际分配范围的 NPU byte tensor 和真实 stream 交给 `assets/include/stage_trace_host.h`：

```cpp
::StageTrace::Capture(workspaceTensor, actualStream, entryName);
```

登记前确认本次调用已插桩。独占分配可由采集列表持有至 flush。共享 workspace 需按下一节安排快照。若同一进程存在多份动态库，把登记和 flush 放在共享同一队列的实现中。

通过目标扩展已有的绑定机制暴露内部回收功能。例如，使用 PyTorch C++ 算子注册时，在项目已有的命名空间中注册：

```cpp
m.def("_flush_device_stage_trace() -> int");
m.impl("_flush_device_stage_trace", TORCH_FN(StageTrace::Flush));
```

从启用了采集的测试入口、worker 的 profiler 停止回调或正常关闭路径调用绑定。只在设置 `STAGE_TRACE_DIR` 时调用，将该调用安排在 runtime 或原 stream 销毁之前。若借助 Python `atexit`，在扩展和 NPU runtime 初始化后注册，并确认业务的退出回调也符合这个顺序。有正常关闭回调的服务优先接入该回调。

## 原生 C++、推理框架 worker 和图回放

在实际提交 kernel 的进程、设备及 stream 所在层完成以下接入。Python 父进程可负责启动与解析，设备数据的保活和回收位于 worker。

1. 复用原有 workspace owner。采集启用且匹配入口时，记录 owner、分配大小、设备、真实 stream、入口名和进程内序号。在成功提交后登记。若接口返回早于实际提交，让回收等待真实提交的完成事件或在对应队列上安排拷贝。
2. 独占分配可保留至 flush。框架共享 pool、executor 内部子算子及图回放可能直接覆盖同一块 GM，即使持有引用也会丢失旧记录。此时在每次被采 launch 后、任何复用或下一次 replay 前，将本次 trace 区经同一 stream 或现有事件依赖快照到独立存储。知道偏移时只复制 trace 区。确保拷贝本身完成后才释放相关分配。
3. 在设备仍可用时按实际设备和 stream 等待记录完成，复制到 Host，按协议校验并保存。可在 worker 的正常停止、已有 profiler 停止或明确采集窗口结束处执行。显式 flush 的目标命令要等被测 worker 完成，父进程随后解析。避免在每个阶段插入额外同步，保留框架已有的依赖和顺序。
4. 对图模式，从实际编译和 replay 路径验证记录归属。若捕获图时只运行一次 Host hook，replay 期间须另有实际的 launch/快照钩子。若目标栈不能接入该路径，可以用已有 Eager 模式做对照并明确只验证了 Eager。无需改动默认图模式。多 rank 按各自 worker 采集，汇总前保留 rank、PID 和设备标识。
5. 复用 `stage_trace_host.h` 的紧凑导出约定。原生代码按随包布局头检查 magic、版本、stride、容量、边界和 checksum，从每个有效槽写入 128 字节头及 `count*32` 字节记录。头内的 stride 仍为原设备槽大小。若无法确定 kernel 区间的偏移，可在有效分配范围内扫描版本化头。输出文件名使用 `rank<rank>_pid<pid>_dev<device>_launch<sequence>_<op>.bin`，入口名用无路径分隔符的标识。每次采集使用独立目录，禁止把原有算子 workspace 内容写进原始文件。

新适配器可以沿用启动器传下的 `STAGE_TRACE_DIR`、`STAGE_TRACE_OP`、`STAGE_TRACE_MAX_LAUNCHES` 保持同一 CLI。若运行可跨节点，确保所有原始记录最终可由解析进程读取，避免节点间同 rank/PID/device/sequence 的文件冲突。每组 rank/进程/设备使用独立的相对计数器起点，跨组时间应独立解读。
