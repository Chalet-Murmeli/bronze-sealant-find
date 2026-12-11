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
响应体返回 `checkpoint_version`、`idempotent_replay`、`ranked_formulas`、`weights`、`audit` 及 `quarantined_count`。发生乐观锁冲突时返回 `409 Conflict`；策略版本不匹配或参数非法返回 `400 Bad Request`。

### `GET /api/bronze/policies`
返回所有保护策略版本列表与当前激活的 `active_policy_revision`。

### `POST /api/bronze/rollback`
支持两种模式：
- `{"action": "policy", "target_policy_revision": "pol-v1", "target_checkpoint_version": 0}`：回滚策略并恢复检查点，清理脏状态。
- `{"action": "retract", "commit_token": "tok-late-002"}`：撤回晚到库房提交批次并按存活提交重算权重。

### `GET /api/bronze/audit`
返回最新对账摘要、历史提交状态统计、权重范数演化及已隔离青铜器记录列表。

## 5. CLI 命令契约

```bash
PYTHONPATH=src python3 -m bronze_sealant_find.cli demo
PYTHONPATH=src python3 -m bronze_sealant_find.cli bench --items 600 --batches 30
PYTHONPATH=src python3 -m bronze_sealant_find.cli fault-replay
PYTHONPATH=src python3 -m bronze_sealant_find.cli serve --host 127.0.0.1 --port 18493
```
