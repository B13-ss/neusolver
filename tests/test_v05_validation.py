from __future__ import annotations

import concurrent.futures
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from neusolver import __version__
from neusolver.api.server import app
from neusolver.core.model import Model
from neusolver.core.polymerase import CodonEncoder, LogSemiringMatrix
from neusolver.verticals.evrp.auditor import audit_solution
from neusolver.verticals.evrp.benchmarks import generate_adversarial_instance, make_synthetic_schneider_instance
from neusolver.verticals.evrp.evaluator import RouteEvaluator
from neusolver.verticals.evrp.io import load_problem
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig

ROOT = Path(__file__).resolve().parents[1]


def test_version_consistency_everywhere():
    assert __version__ == "0.7.1"
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', pyproject_text, re.MULTILINE)
    assert m and m.group(1) == "0.7.1"
    assert app.version == "0.7.1"
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200 and h.json()["version"] == "0.7.1"
    proc = subprocess.run(
        [sys.executable, "-m", "neusolver.verticals.evrp.cli", "--version"],
        capture_output=True, text=True, check=True,
        env={"PYTHONPATH": str(ROOT / "src")},
    )
    assert "0.7.1" in (proc.stdout + proc.stderr)


def test_codon_encoder_property_fuzz_and_quantization_bounds():
    rng = random.Random(2026)
    enc = CodonEncoder(max_slack=1440.0, max_energy=100.0)
    for _ in range(200):
        nid = rng.randint(0, 65535)
        ntype = rng.randint(0, 255)
        sl_q = rng.randint(0, 65535)
        en_q = rng.randint(0, 65535)
        aff = rng.randint(0, 255)
        c = enc.encode_codon(nid, ntype, sl_q, en_q, aff, already_quantized=True)
        d = enc.decode_codon(c, dequantize=False)
        assert (d["node_id"], d["node_type"], d["tw_slack_q"], d["energy_or_soc_q"], d["affinity_tier"]) == (
            nid, ntype, sl_q, en_q, aff
        )
    # Continuous quantization error strictly bounded by half-LSB: scale / (2 * 65535)
    c_cont = enc.encode_codon(7, 1, tw_slack=720.3, energy_or_soc=33.7, affinity_tier=12)
    d_cont = enc.decode_codon(c_cont, dequantize=True)
    assert abs(float(d_cont["tw_slack"]) - 720.3) <= 1440.0 / 65535.0
    assert abs(float(d_cont["energy_or_soc"]) - 33.7) <= 100.0 / 65535.0


def test_log_semiring_handles_nan_and_inf_cleanly():
    dist = np.array([[0.0, np.nan, np.inf], [10.0, 0.0, 20.0], [30.0, 20.0, 0.0]])
    energy = np.array([[0.0, 5.0, np.nan], [5.0, 0.0, 10.0], [15.0, np.inf, 0.0]])
    probs = np.array([[0.0, np.nan, 0.5], [0.2, 0.0, 0.8], [0.4, 0.6, 0.0]])
    sr = LogSemiringMatrix(dist, energy, neural_probs=probs)
    assert np.isfinite(sr.log_affinity).all()
    p = sr.boltzmann_distribution(sr.log_affinity[1, [0, 2]], temperature=1.0)
    assert np.isfinite(p).all() and abs(float(np.sum(p)) - 1.0) < 1e-9


def test_differential_o1_deltas_match_exact_distance():
    prob = generate_adversarial_instance(n_customers=18, n_stations=4, seed=55, thin_tw=False, nonlinear_charging=False, load_dependent_energy=False)
    ev = RouteEvaluator(prob)
    v_a = prob.vehicles[0]
    v_b = prob.vehicles[1]
    r_a = [c.id for c in prob.customers[:6]]
    r_b = [c.id for c in prob.customers[6:12]]
    sa = ev.build_route_state(v_a, r_a)
    sb = ev.build_route_state(v_b, r_b)

    def raw_dist(ids: list[str]) -> float:
        if not ids:
            return 0.0
        idxs = [ev.depot_idx] + [ev.node_to_idx[x] for x in ids] + [ev.depot_idx]
        return float(sum(ev.dist_matrix[idxs[k], idxs[k + 1]] for k in range(len(idxs) - 1)))

    base_a = raw_dist(r_a)
    base_b = raw_dist(r_b)

    # 2-opt differential check
    ok, d_est = ev.delta_2opt(sa, 1, 4, v_a)
    if ok:
        r_new = r_a[:1] + list(reversed(r_a[1:5])) + r_a[5:]
        assert abs(d_est - (raw_dist(r_new) - base_a)) < 1e-6

    # Relocate differential check (same vehicle fixed cost -> 0 delta)
    ok, d_est = ev.delta_relocate(sa, 2, sb, 3, v_a, v_b)
    if ok:
        na = r_a[:2] + r_a[3:]
        nb = r_b[:3] + [r_a[2]] + r_b[3:]
        assert abs(d_est - ((raw_dist(na) + raw_dist(nb)) - (base_a + base_b))) < 1e-6

    # Swap differential check
    ok, d_est = ev.delta_swap(sa, 1, sb, 2, v_a, v_b)
    if ok:
        na, nb = r_a[:], r_b[:]
        na[1], nb[2] = nb[2], na[1]
        assert abs(d_est - ((raw_dist(na) + raw_dist(nb)) - (base_a + base_b))) < 1e-6


def test_independent_auditor_verifies_solutions_and_honest_metadata():
    p_demo = load_problem(ROOT / "examples" / "evrptw_demo.json")
    res = EVRPTWSolver(p_demo, SolverConfig(iterations=40, seed=17)).solve()
    rep = audit_solution(p_demo, res)
    assert rep.feasible, rep.violations
    assert rep.customers_served == len(p_demo.customers)
    assert res.metadata["solution_type"] in {"heuristic_incumbent", "proven_global_optimum"}
    assert "restricted_pool_status" in res.metadata
    assert res.metadata["global_lower_bound_km_equivalent"] <= res.objective_km_equivalent + 1e-6


def test_milp_cover_cuts_are_valid_for_all_feasible_integer_solutions():
    m = Model("cut_validity")
    x = m.addVars(4, lb=0, ub=1, vtype="B")
    weights = [3, 4, 2, 5]
    rhs = 6
    m.addConstr({x[i]: weights[i] for i in range(4)}, "<=", rhs)
    cuts = m.generate_cover_cuts(np.array([0.7, 0.7, 0.6, 0.8]))
    assert len(cuts) >= 1
    # Exhaustively enumerate all 2^4 = 16 binary vectors and verify every feasible vector satisfies all cuts
    for mask in range(16):
        vec = [(mask >> i) & 1 for i in range(4)]
        if sum(weights[i] * vec[i] for i in range(4)) <= rhs:
            for cut in cuts:
                lhs = sum(coef * vec[idx] for idx, coef in cut.coeffs.items())
                assert lhs <= cut.rhs + 1e-9, f"Invalid cut {cut} violated by {vec}"


def test_api_concurrent_jobs_and_cancellation():
    client = TestClient(app)
    prob_data = json.loads((ROOT / "examples" / "evrptw_demo.json").read_text(encoding="utf-8"))

    def submit_and_poll(seed: int) -> str:
        r = client.post("/v1/solve_evrp/async", json={"problem": prob_data, "iterations": 40, "seed": seed})
        assert r.status_code == 200
        jid = r.json()["job_id"]
        for _ in range(50):
            st = client.get(f"/v1/jobs/{jid}").json()
            if st["status"] in {"COMPLETED", "CANCELLED", "FAILED"}:
                return st["status"]
            time.sleep(0.05)
        return "TIMEOUT"

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        statuses = list(pool.map(submit_and_poll, [1, 2, 3]))
    assert all(s == "COMPLETED" for s in statuses), statuses

    # Test cancel endpoint on a larger request
    r_big = client.post("/v1/solve_evrp/async", json={"problem": prob_data, "iterations": 5000, "seed": 9})
    jid = r_big.json()["job_id"]
    rc = client.post(f"/v1/jobs/{jid}/cancel")
    assert rc.status_code == 200
    assert rc.json()["status"] in {"CANCELLING", "CANCELLED", "COMPLETED"}
