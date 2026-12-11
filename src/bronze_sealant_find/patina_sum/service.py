"""Deterministic exact-precision multi-storeroom feature and gradient reducer."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, localcontext
import hashlib
import math
from typing import Iterable, Sequence

from bronze_sealant_find.chloride_gate.contracts import GatedCandidate
from bronze_sealant_find.relic_batch.contracts import FEATURE_NAMES

from .contracts import FIXED_SCALE_INT, FinalizedReduction, PartialReductionShard

_DIM_COUNT = len(FEATURE_NAMES)
_SCALE_DEC = Decimal(FIXED_SCALE_INT)


def _quantize_decimal(value: Decimal) -> int:
    return int((value * _SCALE_DEC).to_integral_value(rounding=ROUND_HALF_EVEN))


def _quantize_float(value: float) -> int:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite scalar cannot be reduced: {value!r}")
    return _quantize_decimal(Decimal(str(value)))


class PatinaDeterministicReducer:
    """Guarantees bit-identical reductions across single, micro-batch, full, shuffled, and sharded modes."""

    def reduce_shard(
        self,
        items: Sequence[GatedCandidate],
        weights: Sequence[float],
        bias: float,
        shard_label: str = "shard",
    ) -> PartialReductionShard:
        if len(weights) != _DIM_COUNT:
            raise ValueError(f"Expected {_DIM_COUNT} feature weights, got {len(weights)}")

        ordered = sorted(items, key=lambda g: g.scaled.candidate.canonical_key())
        active_cnt = blank_skipped = quar_skipped = 0
        sum_w_q = sum_score_q = sum_gb_q = sum_sq_res_q = 0
        sum_feat_q = [0] * _DIM_COUNT
        sum_gw_q = [0] * _DIM_COUNT
        keys: list[tuple[str, str, str, int]] = []

        with localcontext() as ctx:
            ctx.prec = 34
            w_dec = [Decimal(str(v)) for v in weights]
            b_dec = Decimal(str(bias))
            two = Decimal("2")
            for item in ordered:
                cand = item.scaled.candidate
                if cand.is_blank_formula or not cand.formula_code.strip():
                    blank_skipped += 1
                    continue
                if not item.scaled.is_valid or item.is_quarantined or item.effective_weight <= 0.0:
                    quar_skipped += 1
                    continue
                eff_w = Decimal(str(item.effective_weight))
                feats = [Decimal(str(x)) for x in item.scaled.scaled_features]
                target = Decimal(str(cand.protection_score))
                pred = b_dec + sum(w_dec[d] * feats[d] for d in range(_DIM_COUNT))
                residual = pred - target

                sum_w_q += _quantize_decimal(eff_w)
                sum_score_q += _quantize_decimal(eff_w * target)
                sum_gb_q += _quantize_decimal(two * eff_w * residual)
                sum_sq_res_q += _quantize_decimal(eff_w * residual * residual)
                for dim in range(_DIM_COUNT):
                    sum_feat_q[dim] += _quantize_decimal(eff_w * feats[dim])
                    sum_gw_q[dim] += _quantize_decimal(two * eff_w * residual * feats[dim])
                active_cnt += 1
                keys.append(cand.canonical_key())

        return PartialReductionShard(
            shard_label, active_cnt, blank_skipped, quar_skipped, sum_w_q,
            tuple(sum_feat_q), sum_score_q, tuple(sum_gw_q), sum_gb_q, sum_sq_res_q, tuple(keys),
        )

    def merge_shards(self, shards: Iterable[PartialReductionShard]) -> PartialReductionShard:
        active_cnt = blank_skipped = quar_skipped = 0
        sum_w_q = sum_score_q = sum_gb_q = sum_sq_res_q = 0
        sum_feat_q = [0] * _DIM_COUNT
        sum_gw_q = [0] * _DIM_COUNT
        all_keys: list[tuple[str, str, str, int]] = []

        for sh in shards:
            active_cnt += sh.active_count
            blank_skipped += sh.blank_skipped
            quar_skipped += sh.quarantined_skipped
            sum_w_q += sh.sum_weight_q
            sum_score_q += sh.sum_weighted_score_q
            sum_gb_q += sh.sum_grad_bias_q
            sum_sq_res_q += sh.sum_sq_residual_q
            for dim in range(_DIM_COUNT):
                sum_feat_q[dim] += sh.sum_weighted_features_q[dim]
                sum_gw_q[dim] += sh.sum_grad_weights_q[dim]
            all_keys.extend(sh.canonical_keys)

        all_keys.sort()
        return PartialReductionShard(
            "merged", active_cnt, blank_skipped, quar_skipped, sum_w_q,
            tuple(sum_feat_q), sum_score_q, tuple(sum_gw_q), sum_gb_q, sum_sq_res_q, tuple(all_keys),
        )

    def finalize_shard(self, shard: PartialReductionShard) -> FinalizedReduction:
        fingerprint = self._compute_fingerprint(shard.canonical_keys)
        if shard.active_count == 0 or shard.sum_weight_q <= 0:
            zeros = (0.0,) * _DIM_COUNT
            return FinalizedReduction(
                0, shard.blank_skipped, shard.quarantined_skipped, 0.0, zeros, 0.0, zeros, 0.0, 0.0, fingerprint
            )

        with localcontext() as ctx:
            ctx.prec = 34
            denom = Decimal(shard.sum_weight_q)
            total_w = float(denom / _SCALE_DEC)
            mean_feats = tuple(float(Decimal(shard.sum_weighted_features_q[d]) / denom) for d in range(_DIM_COUNT))
            mean_score = float(Decimal(shard.sum_weighted_score_q) / denom)
            grad_w = tuple(float(Decimal(shard.sum_grad_weights_q[d]) / denom) for d in range(_DIM_COUNT))
            grad_b = float(Decimal(shard.sum_grad_bias_q) / denom)
            mse = float(Decimal(shard.sum_sq_residual_q) / denom)

        return FinalizedReduction(
            shard.active_count, shard.blank_skipped, shard.quarantined_skipped,
            total_w, mean_feats, mean_score, grad_w, grad_b, mse, fingerprint,
        )

    def reduce_micro_batches(
        self,
        batches: Sequence[Sequence[GatedCandidate]],
        weights: Sequence[float],
        bias: float,
    ) -> FinalizedReduction:
        shards = [self.reduce_shard(b, weights, bias, f"mb-{i}") for i, b in enumerate(batches)]
        return self.finalize_shard(self.merge_shards(shards))

    @staticmethod
    def _compute_fingerprint(keys: Sequence[tuple[str, str, str, int]]) -> str:
        hasher = hashlib.sha256()
        for relic_id, formula, room, ts in keys:
            hasher.update(f"{relic_id}|{formula}|{room}|{ts}\n".encode("utf-8"))
        return hasher.hexdigest()[:16]

    @staticmethod
    def quantize_score(score: float) -> int:
        return _quantize_float(score)
