"""Polymerase-Log Transduction Engine for NeuSolver.

Combines:
1. ``CodonEncoder``: 64-bit hierarchical bit-packed node/arc encoding (``uint64``).
2. ``LogSemiringMatrix``: numerically stable Log-Affinity Tensor and ``logsumexp`` algebra.
3. ``PolymeraseTransducer``: sliding-bubble RNA Polymerase transducer with immediate
   proofreading checkpoints (charger excision or early branch pruning) and alternative
   exon splicing (intra-bubble 2-opt/3-opt reordering + parent strand crossover).
4. ``ParallelPolymeraseSwarm``: vectorized multi-cursor Log-Boltzmann swarm generator
   producing diverse, strictly feasible elite route pools at high throughput.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# 1. 64-Bit Hierarchical Codon Encoder
# ---------------------------------------------------------------------------
# Bit layout (64 bits total):
#   Bits  0..15 (16 bits): node_id          (0 .. 65535)
#   Bits 16..23 ( 8 bits): node_type        (0=Depot, 1=Customer, 2=Fast Charger, 3=Slow Charger)
#   Bits 24..39 (16 bits): tw_slack_q       (quantized time-window slack, 0 .. 65535)
#   Bits 40..55 (16 bits): energy_or_soc_q  (quantized energy cost or SoC, 0 .. 65535)
#   Bits 56..63 ( 8 bits): affinity_tier    (neural/priority tier, 0 .. 255)

_NODE_ID_MASK = np.uint64(0xFFFF)
_NODE_TYPE_MASK = np.uint64(0xFF)
_SLACK_MASK = np.uint64(0xFFFF)
_ENERGY_MASK = np.uint64(0xFFFF)
_AFFINITY_MASK = np.uint64(0xFF)

_NODE_TYPE_SHIFT = np.uint64(16)
_SLACK_SHIFT = np.uint64(24)
_ENERGY_SHIFT = np.uint64(40)
_AFFINITY_SHIFT = np.uint64(56)


class CodonEncoder:
    """Lossless 64-bit bit-packer for cache-resident EVRPTW codon strands."""

    NODE_DEPOT = 0
    NODE_CUSTOMER = 1
    NODE_FAST_CHARGER = 2
    NODE_SLOW_CHARGER = 3

    def __init__(self, max_slack: float = 1440.0, max_energy: float = 200.0):
        self.max_slack = max(float(max_slack), 1e-6)
        self.max_energy = max(float(max_energy), 1e-6)

    def quantize_16(self, value: float | np.ndarray, scale_max: float) -> np.ndarray | int:
        if isinstance(value, np.ndarray):
            norm = np.clip(value / scale_max, 0.0, 1.0)
            return np.rint(norm * 65535.0).astype(np.uint64)
        norm = max(0.0, min(1.0, float(value) / scale_max))
        return int(round(norm * 65535.0))

    def dequantize_16(self, q: int | np.ndarray, scale_max: float) -> float | np.ndarray:
        if isinstance(q, np.ndarray):
            return (q.astype(np.float64) / 65535.0) * scale_max
        return (float(q) / 65535.0) * scale_max

    def encode_codon(
        self,
        node_id: int,
        node_type: int,
        tw_slack: float | int = 0.0,
        energy_or_soc: float | int = 0.0,
        affinity_tier: int = 0,
        *,
        already_quantized: bool = False,
    ) -> np.uint64:
        nid = np.uint64(int(node_id) & 0xFFFF)
        ntype = np.uint64(int(node_type) & 0xFF)
        if already_quantized:
            sl_q = np.uint64(int(tw_slack) & 0xFFFF)
            en_q = np.uint64(int(energy_or_soc) & 0xFFFF)
        else:
            sl_q = np.uint64(int(self.quantize_16(float(tw_slack), self.max_slack)) & 0xFFFF)
            en_q = np.uint64(int(self.quantize_16(float(energy_or_soc), self.max_energy)) & 0xFFFF)
        aff = np.uint64(int(affinity_tier) & 0xFF)
        return (
            nid
            | (ntype << _NODE_TYPE_SHIFT)
            | (sl_q << _SLACK_SHIFT)
            | (en_q << _ENERGY_SHIFT)
            | (aff << _AFFINITY_SHIFT)
        )

    def decode_codon(self, codon: int | np.uint64, *, dequantize: bool = True) -> dict[str, int | float]:
        c = np.uint64(codon)
        nid = int(c & _NODE_ID_MASK)
        ntype = int((c >> _NODE_TYPE_SHIFT) & _NODE_TYPE_MASK)
        sl_q = int((c >> _SLACK_SHIFT) & _SLACK_MASK)
        en_q = int((c >> _ENERGY_SHIFT) & _ENERGY_MASK)
        aff = int((c >> _AFFINITY_SHIFT) & _AFFINITY_MASK)
        return {
            "node_id": nid,
            "node_type": ntype,
            "tw_slack": self.dequantize_16(sl_q, self.max_slack) if dequantize else sl_q,
            "energy_or_soc": self.dequantize_16(en_q, self.max_energy) if dequantize else en_q,
            "tw_slack_q": sl_q,
            "energy_or_soc_q": en_q,
            "affinity_tier": aff,
        }

    def encode_sequence(
        self,
        node_ids: np.ndarray,
        node_types: np.ndarray,
        tw_slacks: np.ndarray,
        energies: np.ndarray,
        affinity_tiers: np.ndarray,
        *,
        already_quantized: bool = False,
    ) -> np.ndarray:
        """Vectorized encoding of node/arc arrays into contiguous ``uint64`` codons."""
        nid = np.asarray(node_ids, dtype=np.uint64) & _NODE_ID_MASK
        ntype = np.asarray(node_types, dtype=np.uint64) & _NODE_TYPE_MASK
        if already_quantized:
            sl_q = np.asarray(tw_slacks, dtype=np.uint64) & _SLACK_MASK
            en_q = np.asarray(energies, dtype=np.uint64) & _ENERGY_MASK
        else:
            sl_q = np.asarray(self.quantize_16(np.asarray(tw_slacks, dtype=np.float64), self.max_slack), dtype=np.uint64) & _SLACK_MASK
            en_q = np.asarray(self.quantize_16(np.asarray(energies, dtype=np.float64), self.max_energy), dtype=np.uint64) & _ENERGY_MASK
        aff = np.asarray(affinity_tiers, dtype=np.uint64) & _AFFINITY_MASK
        return np.ascontiguousarray(
            nid
            | (ntype << _NODE_TYPE_SHIFT)
            | (sl_q << _SLACK_SHIFT)
            | (en_q << _ENERGY_SHIFT)
            | (aff << _AFFINITY_SHIFT),
            dtype=np.uint64,
        )

    def decode_sequence(self, codons: np.ndarray) -> dict[str, np.ndarray]:
        c = np.asarray(codons, dtype=np.uint64)
        return {
            "node_id": (c & _NODE_ID_MASK).astype(np.int32),
            "node_type": ((c >> _NODE_TYPE_SHIFT) & _NODE_TYPE_MASK).astype(np.int32),
            "tw_slack_q": ((c >> _SLACK_SHIFT) & _SLACK_MASK).astype(np.int32),
            "energy_or_soc_q": ((c >> _ENERGY_SHIFT) & _ENERGY_MASK).astype(np.int32),
            "affinity_tier": ((c >> _AFFINITY_SHIFT) & _AFFINITY_MASK).astype(np.int32),
        }


# ---------------------------------------------------------------------------
# 2. Log-Semiring Transition Tensor
# ---------------------------------------------------------------------------
class LogSemiringMatrix:
    """Unified Log-Affinity Tensor with numerically stable ``logsumexp`` algebra.

    Computes:
        L_ij = alpha * log(P_ij + eps)
             - beta  * log(D_ij + 1)
             - gamma * log(E_ij + 1)
             - delta * TW_Penalty_ij
    """

    def __init__(
        self,
        distance_matrix: np.ndarray,
        energy_matrix: np.ndarray,
        tw_penalty_matrix: np.ndarray | None = None,
        neural_probs: np.ndarray | None = None,
        *,
        alpha: float = 1.25,
        beta: float = 1.50,
        gamma: float = 0.85,
        delta: float = 0.50,
        eps: float = 1e-6,
    ):
        self.dist = np.ascontiguousarray(
            np.nan_to_num(distance_matrix, nan=1e9, posinf=1e9, neginf=0.0), dtype=np.float64
        )
        self.energy = np.ascontiguousarray(
            np.nan_to_num(energy_matrix, nan=1e9, posinf=1e9, neginf=0.0), dtype=np.float64
        )
        n = self.dist.shape[0]
        self.n = n
        self.tw_penalty = (
            np.zeros((n, n), dtype=np.float64)
            if tw_penalty_matrix is None
            else np.ascontiguousarray(
                np.nan_to_num(tw_penalty_matrix, nan=1e6, posinf=1e6, neginf=0.0), dtype=np.float64
            )
        )
        self.probs = (
            np.full((n, n), 1.0 / max(n - 1, 1), dtype=np.float64)
            if neural_probs is None
            else np.ascontiguousarray(
                np.clip(np.nan_to_num(neural_probs, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0),
                dtype=np.float64,
            )
        )
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.delta = float(delta)
        self.eps = float(eps)

        self.log_affinity = np.ascontiguousarray(
            self.alpha * np.log(np.maximum(self.probs, 0.0) + self.eps)
            - self.beta * np.log(np.maximum(self.dist, 0.0) + 1.0)
            - self.gamma * np.log(np.maximum(self.energy, 0.0) + 1.0)
            - self.delta * np.maximum(self.tw_penalty, 0.0),
            dtype=np.float64,
        )
        np.fill_diagonal(self.log_affinity, -1e9)

    @staticmethod
    def logsumexp(values: np.ndarray, axis: int | None = None) -> float | np.ndarray:
        """Numerically stable Log-Sum-Exp reduction avoiding underflow/overflow."""
        arr = np.asarray(values, dtype=np.float64)
        m = np.max(arr, axis=axis, keepdims=True)
        # Guard against all -inf slices
        safe_m = np.where(np.isfinite(m), m, 0.0)
        res = safe_m + np.log(np.sum(np.exp(arr - safe_m), axis=axis, keepdims=True) + 1e-300)
        if axis is None:
            return float(res.item())
        return np.squeeze(res, axis=axis)

    @staticmethod
    def soft_min(values: np.ndarray, temperature: float = 1.0, axis: int | None = None) -> float | np.ndarray:
        """Log-semiring soft minimum: ``-tau * logsumexp(-values / tau)``."""
        tau = max(float(temperature), 1e-6)
        return -tau * LogSemiringMatrix.logsumexp(-np.asarray(values, dtype=np.float64) / tau, axis=axis)

    @staticmethod
    def soft_max(values: np.ndarray, temperature: float = 1.0, axis: int | None = None) -> float | np.ndarray:
        """Log-semiring soft maximum: ``tau * logsumexp(values / tau)``."""
        tau = max(float(temperature), 1e-6)
        return tau * LogSemiringMatrix.logsumexp(np.asarray(values, dtype=np.float64) / tau, axis=axis)

    def boltzmann_distribution(self, logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
        """Compute numerically stable Boltzmann probabilities ``softmax(logits / tau)``."""
        tau = max(float(temperature), 1e-6)
        scaled = np.asarray(logits, dtype=np.float64) / tau
        shifted = scaled - np.max(scaled)
        weights = np.exp(np.clip(shifted, -60.0, 0.0))
        denom = float(np.sum(weights))
        if denom <= 0.0 or not np.isfinite(denom):
            return np.full_like(weights, 1.0 / max(weights.size, 1))
        return weights / denom

    def sequence_log_score(self, seq: list[int] | np.ndarray) -> float:
        """Sum log-affinity transitions along a sequence (pure addition in log space)."""
        if len(seq) < 2:
            return 0.0
        arr = np.asarray(seq, dtype=np.int32)
        return float(np.sum(self.log_affinity[arr[:-1], arr[1:]]))


# ---------------------------------------------------------------------------
# 3. RNA Polymerase Sliding-Bubble Transducer
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class TranscriptionResult:
    valid: bool
    route: list[int]
    log_score: float
    total_distance: float
    remaining_battery: float
    finish_time: float
    total_load: float
    pruned_at_step: int | None = None
    reason: str | None = None
    charger_insertions: int = 0
    spliced_exons: int = 0
    codons: np.ndarray | None = None


class PolymeraseTransducer:
    """Sliding-Bubble RNA Polymerase transducer with proofreading & alternative splicing."""

    def __init__(
        self,
        semiring: LogSemiringMatrix,
        *,
        depot_idx: int = 0,
        station_indices: tuple[int, ...] = (),
        demands: np.ndarray | None = None,
        ready_times: np.ndarray | None = None,
        due_times: np.ndarray | None = None,
        service_times: np.ndarray | None = None,
        capacity: float = 1e9,
        max_battery: float = 1e9,
        initial_battery: float | None = None,
        reserve_battery: float = 0.0,
        speed_kmpm: float = 1.0,
        max_route_minutes: float = 1e9,
        charge_rates_kwh_per_min: np.ndarray | None = None,
        window_size: int = 8,
    ):
        self.semiring = semiring
        self.n = semiring.n
        self.depot_idx = int(depot_idx)
        self.station_indices = tuple(int(s) for s in station_indices)
        self.station_set = set(self.station_indices)

        self.demands = np.zeros(self.n, dtype=np.float64) if demands is None else np.ascontiguousarray(demands, dtype=np.float64)
        self.ready = np.zeros(self.n, dtype=np.float64) if ready_times is None else np.ascontiguousarray(ready_times, dtype=np.float64)
        self.due = np.full(self.n, np.inf, dtype=np.float64) if due_times is None else np.ascontiguousarray(due_times, dtype=np.float64)
        self.service = np.zeros(self.n, dtype=np.float64) if service_times is None else np.ascontiguousarray(service_times, dtype=np.float64)

        self.capacity = float(capacity)
        self.max_battery = float(max_battery)
        self.initial_battery = self.max_battery if initial_battery is None else float(initial_battery)
        self.reserve_battery = float(reserve_battery)
        self.speed_kmpm = max(float(speed_kmpm), 1e-6)
        self.max_route_minutes = float(max_route_minutes)
        self.charge_rates = (
            np.full(self.n, 1.0, dtype=np.float64)
            if charge_rates_kwh_per_min is None
            else np.ascontiguousarray(charge_rates_kwh_per_min, dtype=np.float64)
        )
        self.window_size = max(3, min(16, int(window_size)))
        self.encoder = CodonEncoder(
            max_slack=max(float(np.max(np.where(np.isfinite(self.due), self.due, 0.0))), 1440.0),
            max_energy=max(self.max_battery, 100.0),
        )

    def _find_best_charger(self, curr: int, nxt: int, battery: float) -> int | None:
        """Select highest log-affinity reachable charging station bridging ``curr -> nxt``."""
        if not self.station_indices:
            return None
        usable = self.max_battery - self.reserve_battery
        best_s: int | None = None
        best_score = -1e18
        for s in self.station_indices:
            if s == curr or s == nxt:
                continue
            e1 = float(self.semiring.energy[curr, s])
            if battery - e1 < self.reserve_battery - 1e-9:
                continue
            e2 = float(self.semiring.energy[s, nxt])
            if e2 > usable + 1e-9:
                continue
            score = float(self.semiring.log_affinity[curr, s] + self.semiring.log_affinity[s, nxt])
            if score > best_score:
                best_score = score
                best_s = s
        return best_s

    def splice_exons(self, strand: list[int], bubble_start: int, bubble_end: int) -> tuple[list[int], int]:
        """Perform intra-bubble 2-opt exon reordering to excise high-cost intron crossings.

        Preserves endpoints outside ``[bubble_start, bubble_end)`` and only accepts strictly
        higher log-affinity reorderings that respect time-window ordering.
        """
        if bubble_end - bubble_start < 4:
            return strand, 0
        sub = strand[bubble_start:bubble_end]
        prev_anchor = strand[bubble_start - 1] if bubble_start > 0 else self.depot_idx
        next_anchor = strand[bubble_end] if bubble_end < len(strand) else None
        L = self.semiring.log_affinity
        improved = 0
        # Fast intra-bubble 2-opt exon scan
        for i in range(len(sub) - 1):
            a_prev = prev_anchor if i == 0 else sub[i - 1]
            ai = sub[i]
            for j in range(i + 1, len(sub)):
                aj = sub[j]
                b_next = next_anchor if j == len(sub) - 1 else sub[j + 1]
                old_score = float(L[a_prev, ai]) + (float(L[aj, b_next]) if b_next is not None else 0.0)
                new_score = float(L[a_prev, aj]) + (float(L[ai, b_next]) if b_next is not None else 0.0)
                if new_score > old_score + 1e-6:
                    # Only apply if no customer in reversed segment breaks hard ready->due ordering trivially
                    cand_sub = sub[:i] + list(reversed(sub[i : j + 1])) + sub[j + 1 :]
                    ok_tw = True
                    for k in range(len(cand_sub) - 1):
                        if self.ready[cand_sub[k]] + self.service[cand_sub[k]] > self.due[cand_sub[k + 1]] + 1e-8:
                            ok_tw = False
                            break
                    if ok_tw:
                        sub = cand_sub
                        improved += 1
                        ai = sub[i]
        if improved:
            strand = strand[:bubble_start] + sub + strand[bubble_end:]
        return strand, improved

    def transcribe_route(
        self,
        candidate_sequence: list[int] | np.ndarray,
        *,
        window_size: int | None = None,
        allow_charger_excision: bool = True,
        enable_splicing: bool = True,
        encode_codons: bool = False,
    ) -> TranscriptionResult:
        """Transcribe a candidate codon sequence with proofreading checkpoints and splicing."""
        seq = [int(x) for x in candidate_sequence]
        if not seq:
            return TranscriptionResult(True, [], 0.0, 0.0, self.initial_battery, 0.0, 0.0)

        win = self.window_size if window_size is None else max(3, min(16, int(window_size)))
        battery = self.initial_battery
        time_min = float(self.ready[seq[0]])
        load = float(self.demands[seq[0]]) if seq[0] not in self.station_set and seq[0] != self.depot_idx else 0.0
        total_dist = 0.0
        log_score = 0.0
        charger_insertions = 0
        spliced_count = 0
        exons: list[int] = [seq[0]]

        if load > self.capacity + 1e-9:
            return TranscriptionResult(
                False, exons, float("-inf"), total_dist, battery, time_min, load,
                pruned_at_step=0, reason="capacity_exceeded",
            )

        for step in range(len(seq) - 1):
            curr = exons[-1]
            nxt = seq[step + 1]
            if curr == nxt:
                continue

            e_needed = float(self.semiring.energy[curr, nxt])
            # Proofreading Checkpoint 1: Energy / SoC
            if battery - e_needed < self.reserve_battery - 1e-9:
                if allow_charger_excision:
                    chg = self._find_best_charger(curr, nxt, battery)
                    if chg is not None:
                        d_to_chg = float(self.semiring.dist[curr, chg])
                        e_to_chg = float(self.semiring.energy[curr, chg])
                        time_min += d_to_chg / self.speed_kmpm
                        battery -= e_to_chg
                        # Recharge to full at station
                        chg_min = (self.max_battery - battery) / max(float(self.charge_rates[chg]), 1e-6)
                        time_min += chg_min
                        battery = self.max_battery
                        total_dist += d_to_chg
                        log_score += float(self.semiring.log_affinity[curr, chg])
                        exons.append(chg)
                        charger_insertions += 1
                        curr = chg
                        e_needed = float(self.semiring.energy[curr, nxt])
                if battery - e_needed < self.reserve_battery - 1e-9:
                    return TranscriptionResult(
                        False, exons, float("-inf"), total_dist, battery, time_min, load,
                        pruned_at_step=step, reason="battery_depleted", charger_insertions=charger_insertions,
                    )

            # Proofreading Checkpoint 2: Capacity
            nxt_demand = float(self.demands[nxt]) if nxt not in self.station_set and nxt != self.depot_idx else 0.0
            if load + nxt_demand > self.capacity + 1e-9:
                return TranscriptionResult(
                    False, exons, float("-inf"), total_dist, battery, time_min, load,
                    pruned_at_step=step, reason="capacity_exceeded", charger_insertions=charger_insertions,
                )

            # Proofreading Checkpoint 3: Time Window & Max Duration
            d_leg = float(self.semiring.dist[curr, nxt])
            arr = time_min + d_leg / self.speed_kmpm
            if arr > float(self.due[nxt]) + 1e-8 or arr > self.max_route_minutes + 1e-8:
                return TranscriptionResult(
                    False, exons, float("-inf"), total_dist, battery, time_min, load,
                    pruned_at_step=step, reason="time_window_violated", charger_insertions=charger_insertions,
                )

            # Commit Elongation Step
            battery -= e_needed
            if nxt in self.station_set:
                chg_min = (self.max_battery - battery) / max(float(self.charge_rates[nxt]), 1e-6)
                time_min = arr + chg_min
                battery = self.max_battery
            else:
                time_min = max(arr, float(self.ready[nxt])) + float(self.service[nxt])
            load += nxt_demand
            total_dist += d_leg
            log_score += float(self.semiring.log_affinity[curr, nxt])
            exons.append(nxt)

            # Alternative Splicing within the sliding transcription bubble
            if enable_splicing and len(exons) >= win and len(exons) % max(2, win // 2) == 0:
                b_start = max(1, len(exons) - win)
                b_end = len(exons)
                cand_exons, n_imp = self.splice_exons(exons, b_start, b_end)
                if n_imp > 0:
                    # Accept spliced bubble only if still physically valid (fast linear verify)
                    ok, s_dist, s_bat, s_time, s_score = self._verify_strand_fast(cand_exons)
                    if ok:
                        exons = cand_exons
                        total_dist = s_dist
                        battery = s_bat
                        time_min = s_time
                        log_score = s_score
                        spliced_count += n_imp

        codons_arr: np.ndarray | None = None
        if encode_codons:
            ntypes = np.array(
                [
                    CodonEncoder.NODE_DEPOT if x == self.depot_idx else (
                        CodonEncoder.NODE_FAST_CHARGER if x in self.station_set else CodonEncoder.NODE_CUSTOMER
                    )
                    for x in exons
                ],
                dtype=np.int32,
            )
            slacks = np.array([max(0.0, (self.due[x] if np.isfinite(self.due[x]) else 1440.0) - self.ready[x]) for x in exons], dtype=np.float64)
            energies = np.full(len(exons), max(0.0, battery), dtype=np.float64)
            tiers = np.full(len(exons), 128, dtype=np.int32)
            codons_arr = self.encoder.encode_sequence(np.array(exons, dtype=np.int32), ntypes, slacks, energies, tiers)

        return TranscriptionResult(
            valid=True,
            route=exons,
            log_score=float(log_score),
            total_distance=float(total_dist),
            remaining_battery=float(battery),
            finish_time=float(time_min),
            total_load=float(load),
            charger_insertions=charger_insertions,
            spliced_exons=spliced_count,
            codons=codons_arr,
        )

    def _verify_strand_fast(self, strand: list[int]) -> tuple[bool, float, float, float, float]:
        if not strand:
            return True, 0.0, self.initial_battery, 0.0, 0.0
        battery = self.initial_battery
        time_min = float(self.ready[strand[0]])
        total_dist = 0.0
        log_score = 0.0
        for i in range(len(strand) - 1):
            u, v = strand[i], strand[i + 1]
            e = float(self.semiring.energy[u, v])
            if battery - e < self.reserve_battery - 1e-9:
                return False, 0.0, 0.0, 0.0, float("-inf")
            d = float(self.semiring.dist[u, v])
            arr = time_min + d / self.speed_kmpm
            if arr > float(self.due[v]) + 1e-8 or arr > self.max_route_minutes + 1e-8:
                return False, 0.0, 0.0, 0.0, float("-inf")
            battery -= e
            if v in self.station_set:
                time_min = arr + (self.max_battery - battery) / max(float(self.charge_rates[v]), 1e-6)
                battery = self.max_battery
            else:
                time_min = max(arr, float(self.ready[v])) + float(self.service[v])
            total_dist += d
            log_score += float(self.semiring.log_affinity[u, v])
        return True, total_dist, battery, time_min, log_score

    def splice_recombine(self, route_a: list[int], route_b: list[int]) -> list[int]:
        """Exon-splicing crossover between two parent customer strands.

        Identifies the highest log-affinity contiguous exon in ``route_b`` and splices it
        into the best insertion locus of ``route_a`` while removing duplicate codons.
        """
        if not route_a:
            return list(route_b)
        if not route_b:
            return list(route_a)
        L = self.semiring.log_affinity
        # Extract best contiguous exon from route_b (length 2..max(2, len//2))
        max_len = max(1, min(len(route_b), max(2, len(route_b) // 2)))
        best_exon = route_b[:max_len]
        best_exon_score = -1e18
        for start in range(len(route_b)):
            for length in range(1, min(max_len, len(route_b) - start) + 1):
                seg = route_b[start : start + length]
                if len(seg) == 1:
                    sc = 0.0
                else:
                    sc = sum(float(L[seg[k], seg[k + 1]]) for k in range(len(seg) - 1)) / (len(seg) - 1)
                if sc > best_exon_score:
                    best_exon_score = sc
                    best_exon = seg

        exon_set = set(best_exon)
        backbone = [x for x in route_a if x not in exon_set]
        if not backbone:
            return list(best_exon)

        # Find highest log-affinity splice locus in backbone
        best_pos = 0
        best_gain = -1e18
        for pos in range(len(backbone) + 1):
            prev_n = self.depot_idx if pos == 0 else backbone[pos - 1]
            next_n = self.depot_idx if pos == len(backbone) else backbone[pos]
            gain = (
                float(L[prev_n, best_exon[0]])
                + float(L[best_exon[-1], next_n])
                - float(L[prev_n, next_n])
            )
            if gain > best_gain:
                best_gain = gain
                best_pos = pos
        return backbone[:best_pos] + list(best_exon) + backbone[best_pos:]


# ---------------------------------------------------------------------------
# 4. Multi-Polymerase Parallel Swarm
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class SwarmStats:
    strands_attempted: int
    strands_feasible: int
    strands_pruned: int
    charger_insertions: int
    elapsed_seconds: float
    pruning_rate_pct: float
    strands_per_second: float
    elite_routes: list[TranscriptionResult] = field(default_factory=list)
    unique_feasible_per_second: float = 0.0
    feasible_pct: float = 0.0
    elite_diversity_jaccard: float = 0.0


class ParallelPolymeraseSwarm:
    """Vectorized multi-cursor RNA Polymerase swarm with Log-Boltzmann sampling."""

    def __init__(self, transducer: PolymeraseTransducer, seed: int = 17):
        self.transducer = transducer
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        customer_indices: np.ndarray | list[int],
        *,
        swarm_size: int = 512,
        max_strand_len: int | None = None,
        temperature: float = 1.0,
        top_elite: int = 32,
        allow_charger_excision: bool = True,
        enable_splicing: bool = False,
    ) -> SwarmStats:
        """Transcribe ``swarm_size`` parallel candidate strands via Log-Boltzmann sampling."""
        t0 = time.perf_counter()
        cust = np.asarray(customer_indices, dtype=np.int32)
        n_cust = int(cust.shape[0])
        if n_cust == 0 or swarm_size <= 0:
            return SwarmStats(0, 0, 0, 0, 0.0, 0.0, 0.0, [])

        td = self.transducer
        L = td.semiring.log_affinity
        depot = td.depot_idx
        max_len = min(n_cust, 24) if max_strand_len is None else min(n_cust, max(1, int(max_strand_len)))

        # Precompute top-K candidate lists per node for fast vectorized sampling
        k_sample = min(16, n_cust)
        # Map customer global indices to local positions 0..n_cust-1
        global_to_local = {int(g): i for i, g in enumerate(cust)}

        # Vectorized cursor state arrays (SoA layout for cache locality)
        cur_node = np.full(swarm_size, depot, dtype=np.int32)
        cur_bat = np.full(swarm_size, td.initial_battery, dtype=np.float64)
        cur_time = np.full(swarm_size, float(td.ready[depot]), dtype=np.float64)
        cur_load = np.zeros(swarm_size, dtype=np.float64)
        cur_dist = np.zeros(swarm_size, dtype=np.float64)
        cur_score = np.zeros(swarm_size, dtype=np.float64)
        active = np.ones(swarm_size, dtype=bool)
        pruned_count = 0
        charger_insertions = 0

        # Visited mask: compact bool matrix (swarm_size, n_cust)
        visited = np.zeros((swarm_size, n_cust), dtype=bool)
        strands: list[list[int]] = [[depot] for _ in range(swarm_size)]

        # Precompute Boltzmann promoter distribution from depot
        init_logits = L[depot, cust]
        init_probs = td.semiring.boltzmann_distribution(init_logits, temperature=temperature)
        first_locals = self.rng.choice(n_cust, size=swarm_size, p=init_probs)

        tau = max(float(temperature), 1e-6)
        energy_mat = td.semiring.energy
        dist_mat = td.semiring.dist
        dem_cust = td.demands[cust]
        ready_cust = td.ready[cust]
        due_cust = td.due[cust]
        svc_cust = td.service[cust]
        has_stations = bool(td.station_indices)

        # Step 0: Promoter binding
        for s in range(swarm_size):
            fl = int(first_locals[s])
            nxt = int(cust[fl])
            e = float(energy_mat[depot, nxt])
            if cur_bat[s] - e < td.reserve_battery - 1e-9:
                if allow_charger_excision and has_stations:
                    chg = td._find_best_charger(depot, nxt, float(cur_bat[s]))
                    if chg is not None:
                        d_c = float(dist_mat[depot, chg])
                        cur_bat[s] -= float(energy_mat[depot, chg])
                        cur_time[s] += d_c / td.speed_kmpm + (td.max_battery - cur_bat[s]) / max(float(td.charge_rates[chg]), 1e-6)
                        cur_bat[s] = td.max_battery
                        cur_dist[s] += d_c
                        cur_score[s] += float(L[depot, chg])
                        cur_node[s] = chg
                        strands[s].append(chg)
                        charger_insertions += 1
                        e = float(energy_mat[chg, nxt])
            d = float(dist_mat[cur_node[s], nxt])
            arr = cur_time[s] + d / td.speed_kmpm
            if (
                cur_bat[s] - e < td.reserve_battery - 1e-9
                or dem_cust[fl] > td.capacity + 1e-9
                or arr > due_cust[fl] + 1e-8
            ):
                active[s] = False
                pruned_count += 1
                continue
            cur_bat[s] -= e
            cur_time[s] = max(arr, ready_cust[fl]) + svc_cust[fl]
            cur_load[s] = dem_cust[fl]
            cur_dist[s] += d
            cur_score[s] += float(L[cur_node[s], nxt])
            cur_node[s] = nxt
            visited[s, fl] = True
            strands[s].append(nxt)

        # Elongation steps with immediate proofreading pruning
        for _step in range(1, max_len):
            active_ids = np.flatnonzero(active)
            if active_ids.size == 0:
                break
            for s in active_ids:
                u = int(cur_node[s])
                # Mask already visited or capacity-exceeding customers
                avail_mask = (~visited[s]) & (cur_load[s] + dem_cust <= td.capacity + 1e-9)
                if not np.any(avail_mask):
                    active[s] = False
                    continue
                cand_locals = np.flatnonzero(avail_mask)
                cand_globals = cust[cand_locals]
                if cand_locals.size > k_sample:
                    row_logits = L[u, cand_globals]
                    top_idx = np.argpartition(-row_logits, k_sample)[:k_sample]
                    cand_locals = cand_locals[top_idx]
                    cand_globals = cand_globals[top_idx]
                probs = td.semiring.boltzmann_distribution(L[u, cand_globals], temperature=tau)
                chosen_pos = int(self.rng.choice(cand_locals.size, p=probs))
                cl = int(cand_locals[chosen_pos])
                nxt = int(cand_globals[chosen_pos])

                # Proofreading check
                e = float(energy_mat[u, nxt])
                if cur_bat[s] - e < td.reserve_battery - 1e-9:
                    if allow_charger_excision and has_stations:
                        chg = td._find_best_charger(u, nxt, float(cur_bat[s]))
                        if chg is not None:
                            d_c = float(dist_mat[u, chg])
                            cur_bat[s] -= float(energy_mat[u, chg])
                            cur_time[s] += d_c / td.speed_kmpm + (td.max_battery - cur_bat[s]) / max(float(td.charge_rates[chg]), 1e-6)
                            cur_bat[s] = td.max_battery
                            cur_dist[s] += d_c
                            cur_score[s] += float(L[u, chg])
                            u = chg
                            cur_node[s] = chg
                            strands[s].append(chg)
                            charger_insertions += 1
                            e = float(energy_mat[u, nxt])
                    if cur_bat[s] - e < td.reserve_battery - 1e-9:
                        active[s] = False
                        pruned_count += 1
                        continue

                d = float(dist_mat[u, nxt])
                arr = cur_time[s] + d / td.speed_kmpm
                if arr > due_cust[cl] + 1e-8 or arr > td.max_route_minutes + 1e-8:
                    active[s] = False
                    pruned_count += 1
                    continue

                cur_bat[s] -= e
                cur_time[s] = max(arr, ready_cust[cl]) + svc_cust[cl]
                cur_load[s] += dem_cust[cl]
                cur_dist[s] += d
                cur_score[s] += float(L[u, nxt])
                cur_node[s] = nxt
                visited[s, cl] = True
                strands[s].append(nxt)

        # Finalize valid depot-return elite routes
        feasible_results: list[TranscriptionResult] = []
        seen_signatures: set[tuple[int, ...]] = set()
        for s in range(swarm_size):
            route = strands[s]
            if len(route) < 2:
                continue
            u = route[-1]
            e_ret = float(energy_mat[u, depot])
            d_ret = float(dist_mat[u, depot])
            bat_end = float(cur_bat[s]) - e_ret
            t_end = float(cur_time[s]) + d_ret / td.speed_kmpm
            if bat_end < td.reserve_battery - 1e-9:
                if allow_charger_excision and has_stations:
                    chg = td._find_best_charger(u, depot, float(cur_bat[s]))
                    if chg is not None:
                        d_c = float(dist_mat[u, chg])
                        bat_c = float(cur_bat[s]) - float(energy_mat[u, chg])
                        t_c = float(cur_time[s]) + d_c / td.speed_kmpm + (td.max_battery - bat_c) / max(float(td.charge_rates[chg]), 1e-6)
                        route = route + [chg]
                        bat_end = td.max_battery - float(energy_mat[chg, depot])
                        t_end = t_c + float(dist_mat[chg, depot]) / td.speed_kmpm
                        charger_insertions += 1
            if bat_end < td.reserve_battery - 1e-9 or t_end > td.max_route_minutes + 1e-8:
                continue
            sig = tuple(x for x in route if x in global_to_local)
            if sig in seen_signatures:
                continue
            seen_signatures.add(sig)
            final_route = route + [depot]
            if enable_splicing and len(final_route) >= td.window_size:
                spliced, n_sp = td.splice_exons(final_route, 1, len(final_route) - 1)
                if n_sp > 0:
                    ok, s_dist, s_bat, s_time, s_score = td._verify_strand_fast(spliced)
                    if ok:
                        final_route = spliced
                        cur_dist[s] = s_dist - d_ret
                        bat_end = s_bat
                        t_end = s_time
                        cur_score[s] = s_score
            feasible_results.append(
                TranscriptionResult(
                    valid=True,
                    route=final_route,
                    log_score=float(cur_score[s] + L[route[-1], depot]),
                    total_distance=float(cur_dist[s] + d_ret),
                    remaining_battery=bat_end,
                    finish_time=t_end,
                    total_load=float(cur_load[s]),
                )
            )

        # Rank elites by highest log-affinity per customer visited (encourages dense, low-cost routes)
        feasible_results.sort(
            key=lambda r: -(r.log_score / max(len([x for x in r.route if x in global_to_local]), 1))
        )
        elapsed = max(time.perf_counter() - t0, 1e-9)
        elites = feasible_results[:top_elite]
        # Compute mean pairwise Jaccard distance among elite customer sets (0=identical, 1=disjoint)
        diversity = 0.0
        if len(elites) >= 2:
            sets = [set(x for x in r.route if x in global_to_local) for r in elites]
            pair_sum = 0.0
            pairs = 0
            for i in range(len(sets)):
                for j in range(i + 1, len(sets)):
                    union = len(sets[i] | sets[j])
                    if union > 0:
                        pair_sum += 1.0 - (len(sets[i] & sets[j]) / union)
                        pairs += 1
            diversity = (pair_sum / pairs) if pairs > 0 else 0.0
        return SwarmStats(
            strands_attempted=swarm_size,
            strands_feasible=len(feasible_results),
            strands_pruned=pruned_count,
            charger_insertions=charger_insertions,
            elapsed_seconds=elapsed,
            pruning_rate_pct=(pruned_count / max(swarm_size, 1)) * 100.0,
            strands_per_second=swarm_size / elapsed,
            elite_routes=elites,
            unique_feasible_per_second=len(feasible_results) / elapsed,
            feasible_pct=(len(feasible_results) / max(swarm_size, 1)) * 100.0,
            elite_diversity_jaccard=diversity,
        )
