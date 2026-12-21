from __future__ import annotations

import numpy as np

from neusolver import __version__
from neusolver.verticals.evrp._accel import (
    BACKEND_NAME,
    fast_delta_2opt_star_dist,
    fast_delta_swap_dist,
    fast_find_best_or_opt,
)
from neusolver.verticals.evrp.auditor import audit_solution
from neusolver.verticals.evrp.benchmarks import make_synthetic_schneider_instance
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig


def test_v06_version_and_cpp_backend():
    assert __version__ == "0.7.1"
    assert BACKEND_NAME in {"cpp20-ctypes", "numba-njit", "numpy"}


def test_cpp_or_opt_and_o1_swap_2opt_star_exactness():
    # Build a small 6-node matrix where moving node 1 next to node 4 strictly shortens distance
    dist = np.array([
        [0.0, 10.0, 2.0, 3.0, 10.0, 20.0],
        [10.0, 0.0, 10.0, 10.0, 1.0, 1.0],
        [2.0, 10.0, 0.0, 1.0, 10.0, 20.0],
        [3.0, 10.0, 1.0, 0.0, 2.0, 20.0],
        [10.0, 1.0, 10.0, 2.0, 0.0, 2.0],
        [20.0, 1.0, 20.0, 20.0, 2.0, 0.0],
    ], dtype=np.float64)
    ready = np.zeros(6, dtype=np.float64)
    due = np.full(6, 1000.0, dtype=np.float64)
    svc = np.zeros(6, dtype=np.float64)

    route = np.array([1, 2, 3, 4], dtype=np.int32)
    mv = fast_find_best_or_opt(dist, route, 0, ready, due, svc, speed_kmpm=1.0, max_route_min=1000.0, max_seg_len=3)
    assert mv is not None
    _, _, _, delta = mv
    assert delta < -1.0

    # Verify O(1) swap delta matches manual sum
    d_sw = fast_delta_swap_dist(dist, 0, 1, 2, 3, 4, 5)
    expected_sw = (dist[0, 4] + dist[4, 2] + dist[3, 1] + dist[1, 5]) - (dist[0, 1] + dist[1, 2] + dist[3, 4] + dist[4, 5])
    assert abs(d_sw - expected_sw) < 1e-12

    # Verify O(1) 2-opt* delta matches manual sum
    d_2s = fast_delta_2opt_star_dist(dist, 1, 2, 4, 5)
    expected_2s = (dist[1, 5] + dist[4, 2]) - (dist[1, 2] + dist[4, 5])
    assert abs(d_2s - expected_2s) < 1e-12


def test_v06_solver_uses_or_opt_2opt_star_and_passes_independent_audit():
    prob = make_synthetic_schneider_instance("c101_21", 21, 5, clustered=True, seed=101)
    solver = EVRPTWSolver(
        prob,
        SolverConfig(iterations=60, seed=17, use_gls=True, use_granular_search=True, use_set_partitioning=True),
    )
    res = solver.solve()
    assert res.status == "FEASIBLE"
    rep = audit_solution(prob, res)
    assert rep.feasible, rep.violations
    assert "or_opt_moves" in res.metadata
    assert "two_opt_star_moves" in res.metadata
