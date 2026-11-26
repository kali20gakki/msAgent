# BASE

注册壳与 adapter 入口；不加载模型、不做 forward。

## 输入

- 模型类型/结构来源
- practice 里的算法名
- 现有 adapter 注册表

## 执行

1. 解析 `model_type` 与 adapter 入口。
2. 没有 adapter：按模板创建 adapter 壳。
3. 注册到 `config.ini` / 注册表。
4. 验证 import、类存在、接口签名。

## 输出

- adapter 文件/补丁
- `base_verify.json`：import、注册、`model_type`、接口签名

## 失败

`class_import_failed` / `register_missing` / `model_type_mismatch` → 重试或如实交回。
