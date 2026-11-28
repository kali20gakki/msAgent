# ROTATE

旋转适配（QuaRot 等）；同时负责在可行时补充 fusion groups。

## 输入

- practice 里的旋转算法/参数/层
- adapter 接口
- structure_source

## 执行

1. 实现/安装 Rotate adapter。
2. 按配置做旋转变换，记录层覆盖。
3. 浮点等价/logits 对比；shape/finite/哈希。
4. `structure_effective.fusion_groups`：只有运行时/旋转研究确认时写入，不硬猜。

## 输出

- `rotate_verify.json`
- 旋转配置/层覆盖
- `structure_effective.json`（含可确认的 fusion groups）

## 来源参考

旧 `msmodelslim-model-adapt` skill 仅作只读参考，不在本包复制。
