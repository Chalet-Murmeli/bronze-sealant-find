# 青铜文物脱盐封护液配比检索精排系统设计

## 1. 业务背景与数值等价目标

博物馆青铜器脱盐与封护保护作业往往跨越多个恒温恒湿库房并发采样。每件待处理文物（`relic_query_id`）会关联若干候选脱盐/缓蚀封护液配比（`formula_code`），核心理化指标包括铜锡合金质量比（`cu_sn_ratio`）、表面氯离子含量（`chloride_ppm`）、碱式碳酸铜/氧化亚铜锈层厚度（`patina_thickness_um`）、苯并三氮唑缓蚀剂浓度（`inhibitor_bta_pct`）、丙烯酸封护树脂固含量（`resin_conc_wt`）与库房相对湿度（`rh_exposure_pct`），并辅以历史加速腐蚀试验测得的保护分值（`protection_score`）和库房样本权重（`vault_weight`）。

不同库房的上报切批粒度、候选排序顺序及硬件填充空槽（`is_blank_formula`）差异较大。若直接以常规浮点累加计算特征统计量与排序梯度，会因浮点加法非结合性、大基底偏置有效位抵消、空槽泄漏与分片归约顺序不同，导致相同候选集在单条、微批、全批、乱序、分库房归约五种模式下得出不同的精排权重与推荐顺位。本系统通过规范键排序与定点整数精确归约，确保上述五种执行模式的特征聚合、梯度更新与 Top-K 推荐列表逐比特等价。

## 2. 子包架构与单向依赖图

系统由 8 个物理独立的子包组成，全部跨子包调用仅经过公开门面（`__init__.py`、`contracts.py`、`service.py`），形成严格无环有向图（DAG）：

```text
museum_store (WAL 持久化 / 策略版本 / 乐观锁 / 撤回隔离)
     ▲          ▲                  ▲                 ▲
relic_batch     │                  │                 │
  ▲   ▲   ▲     │                  │                 │
  │   │   └── alloy_scale ─────────┘                 │
  │   │          ▲   ▲                               │
  │   └── chloride_gate ─────────────────────────────┤
  │          ▲     ▲                                 │
  └── patina_sum ──┘                                 │
          ▲                                          │
          └────── coat_ranker ───────────────────────┤
                      ▲                              │
                formula_audit ───────────────────────┘
                      ▲
                 relic_fuzz (五模式验证 / 回滚重放 / 内存基准)
```

各子包职责划分：

1. `museum_store`：SQLite WAL 事务存储，维护 `conservation_policies`、`ranker_checkpoints`、`assay_commit_log` 与 `quarantined_relics` 四张核心表，提供基于 `expected_version` 的乐观锁、基于 `commit_token` 的幂等写入、晚到库房提交撤回及版本回滚隔离。
2. `relic_batch`：将原始候选流切分为固定尺寸微批，标记空白占位配方槽位（`is_blank_formula`），并按化验截止时间戳（`assay_ts <= window_cutoff`）过滤越窗样本。
3. `alloy_scale`：从 `museum_store` 读取当前钉死的保护策略，先剔除 XRF 传感器哨兵值（如负数 ppm、非有限浮点或超量程溢出值），再以首个有效样本为位移锚点执行两阶段无偏方差估计，并对零方差维度启用防除零保护（分母固定回退为 `1.0`）。
4. `chloride_gate`：结合保护策略中的氯离子/湿度阈值与中位数绝对偏差（MAD）检测活跃青铜粉状锈（氯铜矿/副氯铜矿）高危样本，生成 `[0.0, 1.0]` 降权系数，并将超危样本写入 `quarantined_relics` 隔离表。
5. `patina_sum`：将多库房归一化样本与残差梯度按 `(relic_query_id, formula_code, storeroom_id, assay_ts)` 规范键排序后，映射至 `10^12` 定点整数累加器归约并还原为标准浮点，从数学上消除切批大小、顺序与库房分片带来的舍入分叉，同时保证空槽贡献恒为 `0`。
6. `coat_ranker`：基于加权保护分值残差累积梯度，先在全局精确归约后再执行 L2 范数裁剪与步长衰减更新，将新权重以乐观锁持久化至 `museum_store`，并按 `(-score, formula_code, storeroom_id)` 确定性决胜输出 Top-K 推荐配方。
7. `formula_audit`：比较提交前后的 Top-K 顺位重合度、最大分值漂移量、权重增量范数与隔离占比，若超出策略允许阈值则签发 `HOLD` 挂起裁决并写入审计对账记录；`record_dispatch_revision` 还会把安全分发榜单的每次修订（含晚到化验安全翻转、回滚后重试）同步追加为对账摘要。
8. `relic_fuzz`：内置五模式数值等价验证器、并发策略切换与回滚脏态隔离重放器，以及基于 `tracemalloc` 的线性有界内存吞吐基准。
9. `safe_dispatch`（兼容包名 `safety_dispatch`）：在既有精排通道之上提供按 `relic_query_id` 分组的安全级优先榜单（`SAFE/CAUTION/HIGH_RISK/UNVERIFIED` 为主排序键，定点量化分仅作同级决胜），保证“有安全配方的器物首选必为安全配方、高危液不越位、多器物同批不挤榜”；维护 `dispatch_orders/assay_lab_records/dispatch_publications/dispatch_audit_events` 四张表，支持晚到化验按配方身份合并并在同一修订重建推荐与对账、策略回滚/撤回后同单重试生成新修订且不回放撤下榜单、分批归约与整批出榜的榜单签名等价及时延/内存上限校验，并按证据完备度输出 `READY/PROVISIONAL/PENDING_LAB/BLOCKED_*` 的先行放行决策。

## 3. 核心一致性与故障隔离机制

- **空槽零贡献不变量**：所有标记 `is_blank_formula=True` 的占位配方在统计均值/方差、有效样本数、权重总和、梯度向量与 Top-K 候选中均被严格排除，不产生任何非零贡献。
- **位移不变归一化**：面对 `chloride_ppm` 处于 `10^6` 量级高基底偏置或不同库房标尺偏移时，先减去首有效值锚点再汇总中心矩，避免传统单遍平方和公式的大数相减有效位流失。
- **回滚与撤回隔离**：策略回滚（`rollback_policy`）或晚到库房提交撤回（`retract_commit`）均在 SQLite `BEGIN IMMEDIATE` 事务中执行，并清理内存缩放缓存，随后依据存活有效提交日志重放或恢复至基线检查点，确保失败版本或已撤回批次不残留任何权重污染。

## 4. 第二阶段演进扩展点

为便于后续扩展而不破坏现有模块边界，系统预留以下三个清晰演进接缝：

1. **多目标排序损失替换接缝**：`coat_ranker.service.SealantRankerEngine` 将单样本残差梯度计算与全局归约/裁剪解耦，未来可接入成对比较（Pairwise Margin）或列表排序（ListNet）梯度核，直接复用 `patina_sum` 的定点精确归约通道。
2. **外置光谱与理化传感适配器接缝**：`alloy_scale.contracts.XrfSentinelRule` 与 `relic_batch.contracts.AssayCandidate` 采用不可变数据类定义，后续接入便携式拉曼光谱或离子色谱仪实时流时，仅需在接入层扩展字段映射器，无需改动下游归约与持久化契约。
3. **分布式多馆区检查点同步接缝**：`museum_store.contracts.CommitEnvelope` 已内置 `commit_token`、逻辑版本号与 `policy_revision` 钉死字段，后续跨馆区同步可基于现有提交日志实现幂等增量复制与冲突检测。
