# characterization 语料库

characterization 面（收口门 ②）与迁移面（收口门 ④/家法 ③）的事实源。
v7 S0 期本库曾把真机 run 档全保真快照（GB 级）原样入仓——2026-11-11 胖件
commit 压断 origin 拉码后，用户直令「**不允许推 GB 级测试用例文件**」，本库
自此分两层（方案全文：`docs/方案设计/测试用例方案-语料分层与守卫-1111.md`）。

## 两层纪律

- **入仓常驻层（`status: active`）＝蒸馏薄切面**：从全保真档蒸馏出的 KB～MB
  级薄件，随仓库分发到任何克隆、缺席即红（它承诺「在库里」）。命名约定
  `<源档名>-distilled-<冻结日期>`；构建器 `../distill_corpus.py`（单源、
  可复跑）；件内 `_provenance/distill.json` 记蒸馏规则与合成面披露。
  事件流只保留回放消费三类型（`phase_decision`/`op_decision`/
  `code_change`）**逐字提取**（复算/漂移锚零损失），state 薄件与
  `tuning_result.json` 照抄；迁移靶件（v0 形 `hotspots_neutral.json`）为
  合成件、在 provenance 里披露。
- **全保真 local-only 层（`status: local`）＝GB 级真机冻结快照**：不入仓
  （`.gitignore` 拦 + 尺寸守卫测试背书），仅持档机器在场时参跑、缺席软跳
  （`corpus_registry.py` 第三态）。新全保真档照旧登记，`status` 用 `local`；
  其内容不入 git、不上 origin。全保真档的入库纪律（点名排除表裁剪、
  key/凭证扫描后离机）不变——它只是不再随仓库分发。

## 尺寸帽（守卫测试 `../test_repo_hygiene.py` 机器背书）

- `tests/` 下任何 tracked 件 ≤ 5MB；全仓任何 tracked 件 ≤ 20MB；
- `tests/characterization/fixtures/` 的 tracked 面只认 README 与
  `*-distilled-*` 目录——全保真语料进了 tracked 面＝当场红。

## 登记与对账

- 每档一行登记（下方表格）；登记与盘面由
  `corpus_registry.assert_registry_consistent()` 对账：`active` 缺席红、
  `local` 缺席软跳、盘上未登记目录红。
- golden 基线（`../golden/<name>.json`）在语料入库时由当前代码生成一次
  （`CHARZ_UPDATE_GOLDEN=1`，人核 diff 后 commit）——golden 更新＝显式声明
  变化面（收口门 ⑤），永不静默。

## 登记表

| name | provenance | frozen | status |
| --- | --- | --- | --- |
| orch-smoke-distilled-20261111 | 蒸馏自 orch-smoke-20261104104243（入仓薄切面：事件流留回放消费三类型逐字提取＋state 薄件＋⑥e 轮 tuning_result；最高轮 v0 形中性件系合成靶件、迁移搬移面的语料级首验载体） | 2026-11-11 | active |
| run-a-27b-20261107111345 | 1.95 容器面 run A：27B 全弧收官档（四轮全弧，含 ConcatD REDEPLOY→closed）——全保真 local-only | 2026-11-11 | local |
| orch-smoke-20261104104243 | 1.95 orch-smoke：六轮全弧（r4 ACCEPT 回退、r5 ⑥e 误杀刀 966d29b 案发现场、r6 护送终审拒，stop_max_rounds 收口）——全保真 local-only | 2026-11-11 | local |
| run-30b-20261109005059 | 115 30B 在飞档：round-1 判弃弧（GroupedMatmul ⑥e）＋round-2 roundtrip 校准自纠链，attempt-5 停泊点拍照；限流错误体 api_key 指纹等长占位剥除×2（账在 _provenance/ingest.json redactions）——全保真 local-only | 2026-11-11 | local |
