"""Stage 1 of NALE: Reproducible Data Collection Pipeline for NeuSolver v0.6.0.

Collects three strictly typed, leakage-free CSV datasets without modifying ``solver.py``:
1. ``episodes.csv`` — instance features, objective, vehicles, gap, runtime, audit pass.
2. ``telemetry.csv`` — per-iteration incumbent/bound/operator trace emitted via ``on_progress``.
3. ``edges.csv`` — positive (elite-route) and negative (hard-neighbor) edge examples for
   supervised training of ``GNNEdgeScorer``.

Strict split isolation: ``train``, ``validation``, and ``test`` use disjoint instance IDs
and disjoint base seeds so no variant of the same instance leaks across splits.
"""
from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from neusolver.core.neural import build_spatial_temporal_graph
from neusolver.verticals.evrp.auditor import audit_solution
from neusolver.verticals.evrp.benchmarks import make_synthetic_schneider_instance
from neusolver.verticals.evrp.models import Problem
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    train_instances: int = 20
    val_instances: int = 6
    test_instances: int = 6
    seeds_per_instance: int = 2
    min_customers: int = 18
    max_customers: int = 45
    iterations: int = 60
    master_seed: int = 2026
    neg_edges_per_pos: int = 3
    use_polymerase_engine: bool = True
    use_gls: bool = True
    use_set_partitioning: bool = True


class NALEDataCollector:
    """Runs NeuSolver across disjoint train/val/test EVRPTW instances and writes CSV datasets."""

    def __init__(self, output_dir: str | Path, spec: DatasetSpec | None = None):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.spec = spec or DatasetSpec()

    def _generate_instance(self, split: str, idx: int, rng: random.Random) -> tuple[str, Problem]:
        n_cust = rng.randint(self.spec.min_customers, self.spec.max_customers)
        n_stat = max(3, n_cust // 6)
        clustered = rng.choice([True, False])
        nonlinear = rng.choice([True, False])
        family = "c" if clustered else rng.choice(["r", "rc"])
        inst_id = f"{split}_{family}{n_cust}_{idx}"
        # Disjoint seed offset per split guarantees zero cross-split leakage
        split_offset = {"train": 10_000, "validation": 50_000, "test": 90_000}[split]
        prob = make_synthetic_schneider_instance(
            name=inst_id,
            n_customers=n_cust,
            n_stations=n_stat,
            clustered=clustered,
            seed=split_offset + idx * 17 + self.spec.master_seed,
            nonlinear_charging=nonlinear,
        )
        return inst_id, prob

    def collect(self, *, verbose: bool = True) -> dict[str, Any]:
        rng = random.Random(self.spec.master_seed)
        ep_rows: list[dict[str, Any]] = []
        tel_rows: list[dict[str, Any]] = []
        edge_rows: list[dict[str, Any]] = []

        split_counts = [
            ("train", self.spec.train_instances),
            ("validation", self.spec.val_instances),
            ("test", self.spec.test_instances),
        ]

        total_eps = sum(c for _, c in split_counts) * self.spec.seeds_per_instance
        done = 0

        for split, n_inst in split_counts:
            for idx in range(n_inst):
                inst_id, prob = self._generate_instance(split, idx, rng)
                for s_off in range(self.spec.seeds_per_instance):
                    seed = self.spec.master_seed + done * 31 + s_off
                    done += 1

                    cfg = SolverConfig(
                        iterations=self.spec.iterations,
                        seed=seed,
                        use_neural_guidance=True,
                        use_polymerase_engine=self.spec.use_polymerase_engine,
                        polymerase_swarm_size=256 if self.spec.use_polymerase_engine else 0,
                        use_set_partitioning=self.spec.use_set_partitioning,
                        use_gls=self.spec.use_gls,
                    )
                    solver = EVRPTWSolver(prob, cfg)
                    trace: list[dict[str, Any]] = []

                    def on_progress(ev: dict[str, Any]) -> None:
                        trace.append(ev)

                    res = solver.solve(on_progress=on_progress)
                    audit = audit_solution(prob, res)

                    # Episode row
                    ep_rows.append({
                        "split": split,
                        "instance_id": inst_id,
                        "seed": seed,
                        "n_customers": len(prob.customers),
                        "n_stations": len(prob.stations),
                        "n_vehicles": len(prob.vehicles),
                        "nonlinear_cccv": int(prob.vehicles[0].charging_curve is not None),
                        "status": res.status,
                        "objective": round(res.objective_km_equivalent, 4),
                        "total_distance_km": round(res.total_distance_km, 4),
                        "vehicles_used": res.vehicles_used,
                        "global_lower_bound": res.metadata.get("global_lower_bound_km_equivalent", 0.0),
                        "global_gap_pct": res.metadata.get("global_optimality_gap_pct", 0.0),
                        "runtime_ms": round(res.runtime_seconds * 1000.0, 2),
                        "audit_feasible": int(audit.feasible),
                        "unassigned_count": len(res.unassigned_customers),
                        "or_opt_moves": res.metadata.get("or_opt_moves", 0),
                        "two_opt_star_moves": res.metadata.get("two_opt_star_moves", 0),
                        "gls_penalty_updates": res.metadata.get("gls_penalty_updates", 0),
                        "polymerase_strands_per_sec": res.metadata.get("polymerase_strands_per_sec", 0.0),
                    })

                    # Telemetry rows
                    for t in trace:
                        tel_rows.append({
                            "split": split,
                            "instance_id": inst_id,
                            "seed": seed,
                            "iteration": t.get("iteration", 0),
                            "incumbent": t.get("incumbent", 0.0),
                            "dual_bound": t.get("dual_bound", 0.0),
                            "gap_pct": t.get("gap_pct", 0.0),
                            "vehicles_used": t.get("vehicles_used", 0),
                            "elapsed_ms": t.get("elapsed_ms", 0.0),
                            "operator_pair": t.get("operator_pair", ""),
                        })

                    # Supervised edge-scoring examples (only from strictly audited feasible solutions)
                    if res.status == "FEASIBLE" and audit.feasible:
                        graph = build_spatial_temporal_graph(prob, solver.evaluator)
                        pos_arcs: set[tuple[int, int]] = set()
                        for rmetrics in res.routes.values():
                            if not rmetrics.customer_order:
                                continue
                            seq = [solver.evaluator.depot_idx] + [
                                solver.evaluator.node_to_idx[cid] for cid in rmetrics.customer_order
                            ] + [solver.evaluator.depot_idx]
                            for k in range(len(seq) - 1):
                                pos_arcs.add((seq[k], seq[k + 1]))

                        n_all = len(solver.evaluator.all_nodes)
                        for u, v in pos_arcs:
                            ef = graph.edge_features[u, v]
                            edge_rows.append({
                                "split": split,
                                "instance_id": inst_id,
                                "u": u,
                                "v": v,
                                "dist_norm": round(float(ef[0]), 6),
                                "time_norm": round(float(ef[1]), 6),
                                "energy_norm": round(float(ef[2]), 6),
                                "tw_compat": round(float(ef[3]), 6),
                                "label": 1,
                            })
                            # Sample hard negative outgoing arcs from u not in solution
                            neg_cands = [w for w in range(n_all) if w != u and (u, w) not in pos_arcs]
                            if neg_cands:
                                neg_cands.sort(key=lambda w: float(graph.edge_features[u, w, 0]))
                                chosen_negs = neg_cands[: max(1, min(self.spec.neg_edges_per_pos, len(neg_cands)))]
                                for w in chosen_negs:
                                    efn = graph.edge_features[u, w]
                                    edge_rows.append({
                                        "split": split,
                                        "instance_id": inst_id,
                                        "u": u,
                                        "v": w,
                                        "dist_norm": round(float(efn[0]), 6),
                                        "time_norm": round(float(efn[1]), 6),
                                        "energy_norm": round(float(efn[2]), 6),
                                        "tw_compat": round(float(efn[3]), 6),
                                        "label": 0,
                                    })

                    if verbose and (done == 1 or done % max(1, total_eps // 10) == 0 or done == total_eps):
                        print(
                            f"[NALE {done:3d}/{total_eps}] {split:10s} | {inst_id:16s} | "
                            f"cost={res.objective_km_equivalent:7.2f} | audit={audit.feasible} | "
                            f"t={res.runtime_seconds*1000:6.1f}ms"
                        )

        self._write_csv(self.output_dir / "episodes.csv", ep_rows)
        self._write_csv(self.output_dir / "telemetry.csv", tel_rows)
        self._write_csv(self.output_dir / "edges.csv", edge_rows)

        audit_rate = (sum(r["audit_feasible"] for r in ep_rows) / max(len(ep_rows), 1)) * 100.0
        return {
            "episodes": len(ep_rows),
            "telemetry_rows": len(tel_rows),
            "edge_examples": len(edge_rows),
            "audit_pass_pct": round(audit_rate, 2),
            "output_dir": str(self.output_dir),
        }

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
        if not rows:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
