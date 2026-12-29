# msModelSlim EP 实施指南

EP 实施只包含两件事：

1. **模型 EP 化**：让目标模型的 MoE 类在构造时只生成当前 rank 的专家，并在前向中完成 DP+EP 所需的 token 收集、全局路由、本地专家计算和跨 rank 归约。
2. **适配器映射本地化**：把适配器中所有遍历 routed experts 的映射、权重加载与低精度处理限制在当前 rank 的专家区间；共享 norm 且 target 包含需本地化 expert linear 的 `norm-linear` 子图按 §2 规则整体删除。

模型初始化和逐层加载沿用适配器已有流程。以下代码是参考实现，类名、接口和 tensor 布局需按目标模型调整。

参考实现：

- `msmodelslim/model/common/utils.py` — `resolve_expert_ep_range()` / `_get_expert_range()`
- `<model_family>/model.py` — 模型内嵌的 DP+EP MoE forward
- `<model_family>/ep_patches.py` — monkey-patch 方式 EP 改造
- `<model_family>/model_adapter.py` — 适配器映射本地化与 patch 挂载
- `msmodelslim/utils/distributed/dist_helper.py` — `DistHelper.gather_variable_shapes()`

## 1. 模型 EP 化

### 1.1 专家分片

专家 id 始终使用 checkpoint 中的全局 id。适配器用 `_get_expert_range(config)` 取 `(expert_start, expert_end)`；MoE 类构造时用 `resolve_expert_ep_range(num_experts)` 取 `(ep_size, ep_rank, expert_start, expert_end)`。

- 分片是连续的：rank `r` 负责 `[r * n_local, (r + 1) * n_local)`。
- 单进程或未初始化分布式时返回全范围 `[0, num_experts)`。
- `num_experts` 不能被 world size 整除时直接报错，不做不均分回退。
- 专家容器保持全长度 `ModuleList`，非本地槽位为 `None`；`None` 不注册参数，因此不会出现在 `named_parameters()` 中。

```python
# MoE.__init__ 内
ep_size, ep_rank, expert_start, expert_end = resolve_expert_ep_range(num_experts)

self.experts = nn.ModuleList(
    [
        Expert(dim, inter_dim) if expert_start <= i < expert_end else None
        for i in range(num_experts)
    ]
)
```

### 1.2 前向契约

多卡 EP 的 forward 必须同时满足：

- 分布式已初始化且 `world_size > 1` 时启用 DP+EP：收集各 rank 的本地 token（变长时用 `DistHelper.gather_variable_shapes()`），记录本 rank 的 token 切片。
- router 在收集后的完整 token 上计算，expert id 仍是全局 id。
- 只遍历 `[expert_start, expert_end)`，仅计算本地专家；专家输出和 top-k 权重转换到 fp32 后累加。
- 本地专家输出先做 `all_reduce`，shared expert 在归约后只计算/加入一次，再切回本 rank 的 token。
- 所有 rank 上的 collective（`all_gather` / `all_reduce`）必须同序执行；没有分布式时走原 forward 语义。
- 若模型已有 all-to-all dispatch/combine，优先复用原实现，不要额外叠加 DP+EP 闭环。

```python
class MoE(nn.Module):
    def forward(self, x):
        use_dp_ep = dist.is_initialized() and dist.get_world_size() > 1

        if use_dp_ep:
            lens = [torch.zeros(1, dtype=torch.long, device=x.device) for _ in range(dist.get_world_size())]
            dist.all_gather(lens, torch.tensor([x.size(-2)], dtype=torch.long, device=x.device))
            lens = [int(t.item()) for t in lens]
            start = sum(lens[:dist.get_rank()])
            end = start + x.size(-2)
            x = torch.cat(DistHelper.gather_variable_shapes(x), dim=1)

        shape = x.shape
        x = x.view(-1, self.dim)
        weights, indices = self.gate(x)

        y = torch.zeros(x.size(0), x.size(-1), dtype=torch.float32, device=x.device)
        for expert_id in range(self.expert_start, self.expert_end):
            idx, top = torch.where(indices == expert_id)
            if idx.numel() == 0:
                continue
            out = self.experts[expert_id](x[idx]).to(torch.float32)
            y[idx] += out * weights[idx, top].unsqueeze(-1).to(torch.float32)

        if use_dp_ep:
            dist.all_reduce(y)

        y += self.shared_experts(x)

        y = y.to(x.dtype).view(shape)
        return y[:, start:end, :] if use_dp_ep else y
```

> 示例假设 gate 返回 `(weights, indices)`，且 `shared_experts` 接受展平后的 token；实际模型若接口不同，按原模型调整。shared expert 在归约后计算全局 token、每个 rank 只取回本 rank 切片，不会重复累加。

### 1.3 两条实现路径与 patch 时机

根据模型类能否直接修改，选择一种路径：

- **模型源码可改**：直接在 MoE 类中实现专家分片构造和 DP+EP forward，不需要 patch。
- **模型源码不可改**（权重目录内的建模文件或外部 `trust_remote_code` 类）：在 `ep_patches.py` 中 patch 目标 MoE 类的 `__init__`（分片构造）和 `forward`（DP+EP 闭环），并遍历 `sys.modules` 与动态加载的建模模块。

monkey-patch 的要求：

- 必须在实际使用的 MoE 类**实例化之前**生效；可放在 `init_model` 或其他统一的构造前准备函数中。
- 动态导入/重新加载后要确认 patch 命中当前使用的类，必要时在模块加载后再应用一次；patch 函数必须幂等（用类属性或模块标记避免重复 patch）。
- 专家分片在 MoE 的 `__init__`/构造阶段根据分布式状态决定，不在 patch 调用时决定。
- 复用适配器已有的逐层加载逻辑，不另建一套全模型初始化。

### 1.4 与逐层加载、权重读取的配合

- `_load_decoder_if_not_exist` 等逐层加载路径构造 MoE 时，直接实例化已 EP 化的 MoE 类，使每层只物化当前 rank 的专家。
- `_get_state_dict` 按 `named_parameters()` 收集 key 时，非本地 `None` 槽位不会出现，因此不会读取非本地专家权重。
- 若通过 `get_weight_map()`（如 `model.safetensors.index.json`）列出权重，index 通常包含全部专家；读取时必须按本地 expert 的 param name 过滤，不能直接使用全量 index。
- packed 3D 专家 checkpoint 只切 `[expert_start:expert_end]` 对应的本地区间；MTP/nextn 中若也含 routed experts，同样按当前 rank 区间构造和加载。
- 不要用 `init_empty_weights` + `to_empty` 替代正常构造后只加载 parameters；非持久 buffer（如 RoPE 的 `inv_freq`）会留下未初始化值。

## 2. 适配器映射本地化

EP 下所有访问 routed experts 的映射与权重路径都必须限制在当前 rank 的专家区间。统一使用 `_get_expert_range(config)` 或运行时 `local_expert_ids`，不要保留全量遍历后在循环里跳过：

- `get_adapter_config_for_subgraph()`（SMOOTH 系列接口共用）：只为本 rank 的本地专家构造 up-down 等独立的 AdapterConfig；共享 norm 的 norm-linear 按下方规则处理。
- `get_rotate_map()`（QuaRot）：只为本 rank 的本地专家写 gate/up/down 等投影的旋转映射。
- `get_ln_fuse_map()`：norm 融合只指向本地专家的 gate/up 等目标。
- `state_dict` / 自定义权重加载 / 低精度转换：只处理 `named_parameters()` 中实际存在的本地专家；packed 权重只切本地区间。
- 映射中的 expert id 保持 checkpoint 的全局 id，不要改写成 `0..n_local-1` 的本地序号。
- 全局搜索 `range(num_experts)`、`range(n_routed_experts)`、`experts.{i}`、`experts[i]` 等遍历点，逐处确认是否只访问真实存在的本地专家；推荐直接按 `range(expert_start, expert_end)` 构造映射。

**共享 norm 的 norm-linear 删除规则**：对 `post_attention_layernorm` 等共享 norm 的 `norm-linear`，如果 targets 包含需要按 EP 本地化的 expert linear（如 routed experts 的 `gate_proj` / `up_proj` 等），agent 直接删除该 `norm-linear` 子图（不加入 `get_adapter_config_for_subgraph()` 的 AdapterConfig，不为它构造 mapping）：不得做 EP 本地化，不得保留全量消费者，也不得裁成 router/shared 或只声明部分消费者。原因是该子图的 `norm-linear` 参数依赖全部 consumers 的权重统计；EP 下各 rank 只持有本地 expert，若各 rank 用不同 expert 集合计算 scale，同一共享 norm 会在不同 rank 上被施加不同变换，导致计算流不等价。

单进程或未初始化分布式时 `_get_expert_range` 返回全范围，映射行为与未启用 EP 时一致。
