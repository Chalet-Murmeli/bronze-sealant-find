> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# bronze-sealant-find

青铜文物脱盐封护液配比检索与微批梯度累积精排引擎（纯 Python 3.11 标准库，零第三方依赖）。

面向博物馆多库房青铜器脱盐除氯与缓蚀封护场景，对候选封护液配方（铜锡比、氯离子浓度、锈层厚度、苯并三氮唑 BTA 缓蚀剂占比、丙烯酸树脂固含量、库房相对湿度）执行位移不变特征归一化、粉状锈异常氯峰隔离、确定性多库房归约、微批梯度累积更新与确定性 Top-K 精排。

## 快速开始（本机纯 Python 一键验证）

无需安装任何第三方依赖，直接使用 Python 3.11+ 运行全量测试与命令行诊断：

```bash
# 运行全量单元测试（54 条，通常 < 0.5s）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本机已安装 pytest，也可直接运行
PYTHONPATH=src pytest -q

# 运行端到端青铜器脱盐封护配方检索与精排演示
PYTHONPATH=src python3 -m bronze_sealant_find.cli demo

# 运行七项安全分发验收（多器物不挤榜、安全首选、晚到同步、回滚同单重试、分批等价、资源上限、先行放行决策）
PYTHONPATH=src python3 -m bronze_sealant_find.cli dispatch

# 运行五模式数值等价与线性内存基准测试
PYTHONPATH=src python3 -m bronze_sealant_find.cli bench --items 600 --batches 30

# 运行并发版本冲突与策略回滚隔离重放
PYTHONPATH=src python3 -m bronze_sealant_find.cli fault-replay

# 启动本地诊断与检索精排 HTTP 服务（默认端口 18493）
PYTHONPATH=src python3 -m bronze_sealant_find.cli serve --host 127.0.0.1 --port 18493
```

## 核心子系统与数据流

| 子包 | 职责 |
|---|---|
| `bronze_sealant_find.relic_batch` | 候选封护液微批切片、空配方槽位掩码标记、化验时间窗截止过滤 |
| `bronze_sealant_find.alloy_scale` | 位移不变特征中心化归一化、XRF 传感器哨兵值隔离、零方差防除零保护 |
| `bronze_sealant_find.chloride_gate` | 活跃青铜粉状锈氯离子陡峰检测、稳健降权因子计算与危品隔离裁决 |
| `bronze_sealant_find.patina_sum` | 基于规范键排序与定点整数精确归约的多库房特征/梯度聚合（五模式逐比特等价） |
| `bronze_sealant_find.coat_ranker` | 封护得分残差梯度累积、全局范数裁剪、学习率衰减更新与确定性决胜 Top-K 精排 |
| `bronze_sealant_find.museum_store` | SQLite WAL 持久化、保护策略版本钉死、乐观锁并发提交、幂等防重与晚到库房撤回 |
| `bronze_sealant_find.formula_audit` | 提交前后排序一致性对账、分值漂移遥测、异常批次拦截挂起 |
| `bronze_sealant_find.safe_dispatch` | 按器物分组的安全级优先榜单（SAFE/CAUTION/HIGH_RISK）、首选安全不变量、晚到化验同修订重建与对账、回滚/撤回后同单重试隔离、分批 vs 整批签名等价与时延内存上限、READY/PROVISIONAL/PENDING/BLOCKED 先行放行决策 |
| `bronze_sealant_find.relic_fuzz` | 五模式数值等价模糊验证、策略回滚脏态隔离重放、线性有界内存基线评测 |

## HTTP API 接口

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 健康探针与活动保护策略版本状态 |
| `GET /routes` | 列出所有可用 HTTP 路由 |
| `POST /api/bronze/rank` | 提交多库房青铜封护候选微批，执行归一化、氯害门控、梯度更新并返回 Top-K 配方；响应额外携带 `safety_dispatch` 按器物安全优先榜单与放行决策 |
| `POST /api/bronze/dispatch` | 安全分发入口，返回逐器物 `relics`（安全级优先排序、首选、`release_state`、`deliverable`）、`early_releases`/`final_releases`/`withheld_relics` 与不变量 |
| `GET /api/bronze/dispatch?order_token=...` | 读取某订单最新分发榜单修订；不带 token 时返回各订单最新榜单 |
| `POST /api/bronze/lab-record` | 录入晚到化验记录（`record` 或 `records`），按配方身份合并后重建榜单，返回新修订 `board` 与 `change`，并同步写入对账历史与审计事件 |
| `POST /api/bronze/assay-batch` | 分批录入化验微批（`batch_id` + `candidates`），累积合并后可立即重建榜单 |
| `POST /api/bronze/dispatch-parity` | 校验分批归约与整批出榜的榜单签名一致，并返回时延/内存是否守住上限 |
| `GET /api/bronze/policies` | 查询已注册的文物保护策略版本及当前激活版本 |
| `POST /api/bronze/rollback` | 回滚保护策略或撤回晚到库房提交批次并重建一致权重快照；同时将受影响分发榜单标记 `WITHDRAWN`，同单重试生成新修订且不回放撤下推荐 |
| `GET /api/bronze/audit` | 获取最近批次对账摘要、漂移遥测与危品隔离清单，以及 `dispatch` 分发修订/安全翻转事件流 |

详细架构与契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 安全分发与先行放行契约（`safe_dispatch`）

多件青铜器同批检索时，系统按 `relic_query_id` 分组出榜，组内排序键为
`(安全级, -定点量化分, formula_code, storeroom_id)`，安全级为
`SAFE < CAUTION < HIGH_RISK < UNVERIFIED`（由 `ChlorideSafetyGate` 裁决与可选
`safety_verdict` 注解取更保守者）。由此保证：

- 每件器物都有独立榜单席位，拥有安全配方的器物不会被其他器物的高分配方挤出；
- 同一器物的高危液（`QUARANTINED`/`HIGH_RISK`）永远排在安全液之后；
- 只要器物存在至少一个 `SAFE` 配方，其 `primary_recommendation` 必为 `SAFE`
  （响应 `invariants.all_primary_safe_when_safe_exists` 等五个不变量自检）。

每件器物的放行状态由证据完备度与 `DispatchPolicy` 决定：

| `release_state` | 含义 | 是否可先交 |
|---|---|---|
| `READY` | 化验记录齐备且首选为安全配方 | `FINAL`，进入 `final_releases` |
| `PROVISIONAL` | 已有安全首选但仍有未到化验（`pending_assays`） | `EARLY_RELEASE`，进入 `early_releases`，可先交并标注 provisional |
| `PENDING_LAB` | 尚无有效化验或策略禁止先行放行 | 挂起，进入 `withheld_relics` |
| `BLOCKED_NO_SAFE` / `BLOCKED_HIGH_RISK` | 现有证据下无安全配方 | 挂起并升级人工/补化验 |

晚到化验通过 `POST /api/bronze/lab-record` 录入：按
`(relic_query_id, formula_code, storeroom_id)` 身份以最晚到达记录为准合并，
榜单修订号 +1，返回逐器物 `BoardChange`（含安全级翻转），并在同一修订写入
`dispatch_publications`、`dispatch_audit_events` 与 `FormulaAuditService` 对账历史；
`GET /api/bronze/audit` 的 `dispatch` 块可同步读到。策略回滚/撤回会把受影响修订
标记 `WITHDRAWN`；同一 `commit_token` 重试在恢复后的活动策略下生成新修订
（`retry_after_withdrawal=true`），引擎额外落一个新的存活检查点，绝不返回旧的
撤下榜单或权重。化验分批通过 `POST /api/bronze/assay-batch` 累积，或用
`dispatch-parity`/`cli dispatch` 验证分批合并与整批出榜的榜单签名逐比特一致，
并校验时延（默认 15s）与峰值内存（默认 64 MiB）上限。

## 可选容器化部署

如需在容器内运行 HTTP 服务，可使用单容器 Compose 配置（兼容 Apple Silicon `linux/arm64` 与 `linux/amd64`，镜像内零联网装包）：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18493/healthz
```
