# 适配器注册指南

在 `config/config.ini` 中注册模型与入口。

## 示例

```ini
[ModelAdapter]
my_model = MyModel-7B, MyModel-13B

[ModelAdapterEntryPoints]
my_model = msmodelslim.model.my_model.model_adapter:MyModelAdapter
```

注册完成后，工作期用 editable 安装（改适配器代码即时生效）：

```bash
python -m pip install -e .
```

交付/验收真实安装形态时用 `bash install.sh`（copy 安装）。

**切换到 editable 前必须清掉旧副本**：`pip uninstall -y msmodelslim` 后确认 site-packages 下没有残留的
`msmodelslim/` 目录——旧目录会遮蔽 editable 安装（`import` 仍指向旧副本、新建文件只在旧副本里 import 得到），
再安装。装好后 `python -c "import msmodelslim; print(msmodelslim.__file__)"` 必须指向源码目录。

editable 安装会在仓内建 `msmodelslim/{config,lab_calib,lab_practice}` 符号链接（数据目录单一来源，已被
.gitignore 忽略）；启动时打印的 `config/config.ini is a soft link` 警告属正常。改 `config.ini`
（新增/删除 model_type 注册）后必须重跑一次安装命令，entry point 才会更新，不随源码改动自动刷新。


`entry_points.txt` 由安装命令（setuptools 读取 `config/config.ini`）自动生成，
不要手工编辑仓库内的 `msmodelslim.egg-info/entry_points.txt`，也不要修改
site-packages 里的 dist-info——改了也会在下次安装时被覆盖。

## 未注册不会报错：`default` 兜底

`PluginModelFactory.create()` 在 `model_type` 未命中注册表时**不会抛异常**，而是回退到
`default` 入口并返回 `DefaultModelAdapter`。因此：

```python
adapter = PluginModelFactory().create("MyModel-7B", "/path/to/model")
type(adapter).__name__      # -> DefaultModelAdapter  ← 兜底，不是适配成功
```

判断适配是否真的生效，必须同时检查注册表命中与 adapter 来源模块：

```python
from msmodelslim.model import PluginModelFactory
factory = PluginModelFactory()
registered = "MyModel-7B" in factory._get_model_map()
adapter = factory.create("MyModel-7B", "/path/to/model")
assert registered and not type(adapter).__module__.startswith("msmodelslim.model.default")
```

## DiT / 多模态生成模型

### 单网络 DiT

```ini
[ModelAdapter]
my_dit = MyDiT-Model

[ModelAdapterEntryPoints]
my_dit = msmodelslim.model.my_dit.model_adapter:MyDiTModelAdapter
```

### 双/多专家 DiT（每个场景一个 loader）

```ini
[ModelAdapter]
my_model_scene_a = MyModel-SceneA
my_model_scene_b = MyModel-SceneB

[ModelAdapterEntryPoints]
my_model_scene_a = msmodelslim.model.my_model.scene_a.loader:MySceneAAdapterLoader
my_model_scene_b = msmodelslim.model.my_model.scene_b.loader:MySceneBAdapterLoader
```

### 注册名与 alias

- 注册名（key）必须命中 `[ModelAdapter]` 中声明的别名之一
- `--model_type` 传 key / alias 任一都可命中

### 与 LLM/VLM 共用注册机制

DiT 与 LLM/VLM 共用同一 `config/config.ini`；不引入新的注册路径。

### 旧版 Legacy 入口（**仅供主仓历史模型保留**）

> **新接入的 DiT 模型必须统一实现 `MultimodalPipelineInterface`**（重构路径）；不再注册到 `LegacyMultimodalPipelineInterface` 入口。
>
> 历史以 Legacy 注册的 `model_type`（如 `flux1` / `wan2_1`）需在本项目中迁移到重构路径，由 `msmodelslim-model-adapt` 改造主仓入口模块。

---

## 重要：注册名必须与主仓一致

- `model_type`（注册 key）必须与 `msmodelslim/config/config.ini` 主仓完全一致
- 新接入模型按 `model_type` 与权重目录 `config.json` 中的字段一致，或使用 `<org>/<model>` 别名
