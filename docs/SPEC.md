# 数据契约与接口规范

## 1. 核心业务实体：青铜封护候选配方 (`AssayCandidate`)

特征向量顺序固定为 6 维：

| 索引 | 字段名 | 物理含义 | 单位/有效范围 | 哨兵值判定 |
|---:|---|---|---|---|
| 0 | `cu_sn_ratio` | 铜锡合金质量比 | `[0.5, 40.0]` | 非有限数或 `<= 0` 或 `> 1e6` |
| 1 | `chloride_ppm` | 表面可溶氯离子浓度 | `[0.0, 2e7]` ppm（支持高基底偏置） | 非有限数或 `< 0` 或 `> 1e8` |
| 2 | `patina_thickness_um` | 锈层厚度 | `[0.0, 2e7]` um（支持大偏置标定） | 非有限数或 `< 0` 或 `> 1e8` |
| 3 | `inhibitor_bta_pct` | 苯并三氮唑（BTA）缓蚀剂质量分数 | `[0.0, 15.0]` % | 非有限数或 `< 0` 或 `> 100` |
| 4 | `resin_conc_wt` | 丙烯酸封护树脂固含量 | `[0.0, 35.0]` wt% | 非有限数或 `< 0` 或 `> 100` |
| 5 | `rh_exposure_pct` | 库房相对湿度 | `[5.0, 100.0]` %RH | 非有限数或 `< 0` 或 `> 100` |

辅助元数据字段：

- `relic_query_id` (`str`)：待保护青铜文物查询批次编号，如 `REL-SHANG-0042`。
- `formula_code` (`str`)：候选脱盐封护液配方编号，如 `BTA30-B72-04`。
- `storeroom_id` (`str`)：采样库房分片编号，如 `VAULT-NORTH-A`。
- `protection_score` (`float`)：加速腐蚀试验保护效果标签分值，区间 `[0.0, 100.0]`。
- `vault_weight` (`float`)：库房采样置信权重，`>= 0.0`（空槽强制归零）。
- `is_blank_formula` (`bool`)：微批对齐填充空槽标识，为 `True` 时零贡献。
- `assay_ts` (`int`)：化验采样 Unix 秒级时间戳，用于时间窗截断与晚到撤回校验。

## 2. 数值归约与精排不变量

1. **五模式等价性**：对同一候选集合分别以（a）逐条 `batch_size=1`、（b）微批 `batch_size=k`、（c）全量单批、（d）随机乱序排列、（e）按 `storeroom_id` 分片后合并五种方式归约，最终聚合特征均值、有效权重和、梯度向量、更新后精排权重及 Top-K 配方序列必须逐比特一致。
2. **位移不变性**：对 `chloride_ppm` 或 `patina_thickness_um` 整体叠加常量大偏置 `C`（如 `+1e6`），中心化标准差与归一化后特征向量误差不超过 `1e-9`。
3. **零方差保护**：若某特征维度在全部有效样本上取值恒定（方差 `<= 1e-12`），缩放分母固定取 `1.0`，归一化结果取 `0.0`，并在 `ScaleSnapshot.zero_var_dims` 中记录维度名。
4. **空槽零泄漏**：向候选列表追加任意数量 `is_blank_formula=True` 的占位记录，不改变归一化统计量、梯度更新结果及 Top-K 排序输出。
5. **确定性决胜**：若两个配方精排得分差值在定点量化后完全相等，按 `(formula_code 升序, storeroom_id 升序)` 固定排序。

## 3. SQLite WAL 持久化表结构 (`museum_store`)

| 表名 | 主键 / 唯一约束 | 关键字段与用途 |
|---|---|---|
| `conservation_policies` | `policy_revision` (PK) | `is_active`, `chloride_alarm_ppm`, `rh_alarm_pct`, `max_grad_norm`, `base_lr`, `lr_decay`, `drift_hold_threshold`, `created_ts` |
| `ranker_checkpoints` | `checkpoint_version` (PK) | `policy_revision`, `weights_json`, `bias`, `step_count`, `commit_token`, `is_retracted`, `updated_ts` |
| `assay_commit_log` | `commit_token` (PK) | `storeroom_id`, `policy_revision`, `base_version`, `resulting_version`, `candidate_count`, `effective_weight`, `payload_json`, `status` (`ACTIVE`/`RETRACTED`/`ROLLED_BACK`), `window_cutoff`, `committed_ts` |
| `quarantined_relics` | `quarantine_id` (AUTOINCREMENT) | `commit_token`, `relic_query_id`, `formula_code`, `storeroom_id`, `chloride_ppm`, `rh_exposure_pct`, `severity_score`, `reason`, `recorded_ts` |
| `dispatch_orders` | `order_token` (PK) | `policy_revision`, `request_json`, `fingerprint`, `source` (`rank`/`assay_batch`), `status` (`OPEN`/`WITHDRAWN`), `created_ts`, `updated_ts` |
| `assay_lab_records` | `record_id` (AUTOINCREMENT), `UNIQUE(order_token, record_key, assay_ts)` | `order_token`, `batch_id`, `relic_query_id`, `formula_code`, `storeroom_id`, `assay_ts`, `record_key` (`relic\|formula\|room`), `payload_json`, `safety_override`, `ingest_seq`, `created_ts` |
| `dispatch_publications` | `publication_id` (AUTOINCREMENT), `UNIQUE(order_token, revision)` | `order_token`, `revision`, `attempt_no`, `policy_revision`, `commit_token`, `checkpoint_version`, `status` (`PUBLISHED`/`WITHDRAWN`/`SUPERSEDED`), `board_json`, `fingerprint`, `change_json`, `created_ts` |
| `dispatch_audit_events` | `event_id` (AUTOINCREMENT) | `order_token`, `revision`, `event_type` (`BOARD_PUBLISHED`/`BOARD_REPUBLISHED`/`ORDER_RETRY_AFTER_WITHDRAWAL`/`SAFETY_CONCLUSION_CHANGED`/`LATE_ASSAY_REBUILT`/`ASSAY_BATCH_MERGED`/`PUBLICATION_WITHDRAWN`), `policy_revision`, `detail_json`, `created_ts` |

分发榜单的安全级枚举固定为 `SAFE < CAUTION < HIGH_RISK < UNVERIFIED`：
`ChlorideSafetyGate` 的 `PASS`/`DOWNWEIGHTED`/`QUARANTINED` 分别映射前三级；
候选 payload 可携带 `safety_verdict`（兼容 `safety_level`/`risk_level`/
`safety_class`/`formula_safety`/`is_safe_formula`/`safe` 等键）与
`safety_tags`/`risk_tags`/`hazard_flags` 注解，仲裁时取更保守层级，
显式 `SAFE` 不能覆盖 `QUARANTINED`。组内排序键固定为
`(safety_rank, -quantized_score, formula_code, storeroom_id)`。

## 4. HTTP API 契约

### `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "bronze_sealant_find",
  "active_policy_revision": "pol-v1",
  "checkpoint_version": 0
}
```

### `GET /routes`
返回 `200 OK` 及全部注册路径数组。

### `POST /api/bronze/rank`
请求体：
```json
{
  "commit_token": "tok-north-001",
  "expected_version": 0,
  "policy_revision": "pol-v1",
  "window_cutoff": 1735689600,
  "batch_size": 4,
  "top_k": 3,
  "candidates": [
    {
      "relic_query_id": "REL-ZHOU-01",
      "formula_code": "BTA30-B72-01",
      "storeroom_id": "VAULT-A",
      "cu_sn_ratio": 4.8,
      "chloride_ppm": 185.0,
      "patina_thickness_um": 42.5,
      "inhibitor_bta_pct": 3.0,
      "resin_conc_wt": 8.5,
      "rh_exposure_pct": 44.0,
      "protection_score": 89.2,
      "vault_weight": 1.2,
      "is_blank_formula": false,
      "assay_ts": 1735680000
    }
  ]
}
```
响应体返回 `checkpoint_version`、`idempotent_replay`、`ranked_formulas`、`weights`、`audit`、`quarantined_count`、`commit_status`、`replay_after_withdrawal` 及 `safety_dispatch`（逐器物安全优先榜单，结构见下）。发生乐观锁冲突时返回 `409 Conflict`；策略版本不匹配或参数非法返回 `400 Bad Request`。

`POST /api/bronze/rank` 与 `POST /api/bronze/dispatch` 均接受可选字段
`pending_assays`（`{relic_query_id: 未到化验数}`）、`expected_relic_query_ids`
（本次应覆盖的器物清单）与 `per_relic_top_k`（`0` 表示每器物返回全部配方）。
`safety_dispatch` 响应的核心结构：

```json
{
  "order_token": "tok-north-001",
  "revision": 1,
  "policy_revision": "pol-v1",
  "checkpoint_version": 1,
  "retry_after_withdrawal": false,
  "relic_count": 3,
  "deliverable_count": 2,
  "final_releases": ["<FormulaRecommendation>"],
  "early_releases": ["<FormulaRecommendation>"],
  "withheld_relics": ["REL-X"],
  "relics": [
    {
      "relic_query_id": "REL-ZHOU-01",
      "release_state": "READY",
      "delivery_class": "FINAL",
      "deliverable": true,
      "primary_recommendation": {"formula_code": "BTA30-B72-01", "safety_tier": "SAFE", "safe": true, "...": "..."},
      "primary_is_safe": true,
      "recommendations": ["<FormulaRecommendation>"],
      "safe_formula_codes": ["BTA30-B72-01"],
      "pending_assay_count": 0,
      "reasons": ["all_assay_records_present", "safety_first_primary_verified"]
    }
  ],
  "change": null,
  "fingerprint": "board-signature-16hex",
  "invariants": {
    "all_primary_safe_when_safe_exists": true,
    "safety_order_respected": true,
    "all_deliverable_primaries_safe": true,
    "no_blank_formula_in_board": true,
    "every_requested_relic_covered": true
  }
}
```

### `GET /api/bronze/dispatch`
查询参数 `order_token` 存在时返回该订单最新 `DispatchBoard`（不存在返回 `404`）；
否则返回 `{"boards": [...]}` 各订单最新修订。兼容路径
`/api/bronze/recommendations`。

### `POST /api/bronze/lab-record`（晚到化验同步更新）
请求体：`{"order_token": "...", "record": <AssayCandidate>, "records": [<AssayCandidate>], "note": "...", "pending_assays": {...}, "expected_relic_query_ids": [...]}`
（也兼容把候选字段平铺在顶层，以及路径别名 `/api/bronze/assay-record`、
`/api/bronze/late-assay`、`/api/bronze/assay-update`）。订单不存在返回 `404`；
成功返回 `{"order_token", "revision", "board": <DispatchBoard>, "change": <BoardChange>, "audit": <dispatch 快照>}`。
该调用在持久化层追加 `assay_lab_records`、新 `dispatch_publications` 修订与
`dispatch_audit_events`，并向 `FormulaAuditService` 追加一条
`DISPATCH_SAFETY_UPDATED`/`DISPATCH_REBUILT`/`DISPATCH_PUBLISHED` 对账摘要，
推荐与对账共用同一 `revision` 与榜单指纹。

### `POST /api/bronze/assay-batch`（化验分批累积）
请求体：`{"order_token": "...", "batch_id": "...", "candidates": [...], "rebuild": true, ...}`。
按批次写入化验记录；`rebuild=true` 时以
`(relic_query_id, formula_code, storeroom_id)` 身份按 `(assay_ts, ingest_seq, record_id)`
最晚到达者合并后重建榜单并返回 `board`；`rebuild=false` 仅返回入库计数。
别名：`/api/bronze/lab-batch`、`/api/bronze/assay-batches`。

### `POST /api/bronze/dispatch-parity`
请求体：`{"candidates": [...], "batch_count": 12}` 或
`{"candidates": [...], "batch_sizes": [20, 20, 20]}`，可选
`max_parity_elapsed_ms`/`max_parity_peak_kib`。返回
`DispatchParityReport`（`parity_exact`、双签名、`max_quantized_score_diff`、
`elapsed_ms`、`peak_kib`、`memory_bounded`、`latency_bounded`、`passed`）。

### `GET /api/bronze/policies`
返回所有保护策略版本列表与当前激活的 `active_policy_revision`。

### `POST /api/bronze/rollback`
支持两种模式：
- `{"action": "policy", "target_policy_revision": "pol-v1", "target_checkpoint_version": 0}`：回滚策略并恢复检查点，清理脏状态；同时把 `policy_revision != 目标` 或 `checkpoint_version > 恢复点` 的 `dispatch_publications` 标记 `WITHDRAWN`，响应含 `withdrawn_publications`。
- `{"action": "retract", "commit_token": "tok-late-002"}`：撤回晚到库房提交批次并按存活提交重算权重；同时将该订单的分发榜单标记 `WITHDRAWN`。

回滚/撤回后用同一 `commit_token` 重试 `POST /api/bronze/rank` 或 `/api/bronze/dispatch` 时，幂等账本保留历史 `ROLLED_BACK`/`RETRACTED` 日志，但引擎会基于恢复后的活动策略与基线检查点重新求值并追加一个新的存活检查点（响应 `idempotent_replay=true`、`replay_after_withdrawal=true`、`commit_status` 为原状态），分发服务为该订单生成 `revision+1` 的新 `PUBLISHED` 榜单（`retry_after_withdrawal=true`），绝不返回旧的撤下推荐。健康（`ACTIVE`）token 的普通幂等重试仍返回同一修订榜单。

### `GET /api/bronze/audit`
返回最新对账摘要、历史提交状态统计、权重范数演化及已隔离青铜器记录列表；附加 `dispatch` 块，包含 `dispatch_revision_count`、`publication_status_counts`、各订单最新榜单元数据与最近 `dispatch_audit_events`（含安全级翻转明细）。

## 5. CLI 命令契约

```bash
PYTHONPATH=src python3 -m bronze_sealant_find.cli demo
PYTHONPATH=src python3 -m bronze_sealant_find.cli run        # demo 别名
PYTHONPATH=src python3 -m bronze_sealant_find.cli dispatch  # 七项安全分发验收，全部通过退出码 0
PYTHONPATH=src python3 -m bronze_sealant_find.cli bench --items 600 --batches 30
PYTHONPATH=src python3 -m bronze_sealant_find.cli fault-replay
PYTHONPATH=src python3 -m bronze_sealant_find.cli fuzz       # fault-replay 别名
PYTHONPATH=src python3 -m bronze_sealant_find.cli serve --host 127.0.0.1 --port 18493
```
