# SMOOTH

离群值抑制适配；只适配一次，后续按缓存复用。

## 输入

- practice 里的平滑算法/参数/层
- adapter 接口
- 校准/forward 输出

## 执行

1. 实现/安装 anti-outlier processor。
2. 单算法运行，记录 patch provenance。
3. 前后 logits 对比：shape、finite、哈希。
4. 失败补丁撤回。

## 输出

- `smooth_verify.json`
- 前后 logits `.npy`
- patch diff / revert 记录

## 复用

模型/算法/校准/接口指纹匹配 → `reused`，不重复跑。

## 来源参考

旧 `msmodelslim-anti-outlier-adapt` skill 仅作只读参考，不在本包复制。
