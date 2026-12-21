"""Regression and contract tests for NeuSolver v0.7.1 neuro-symbolic wiring."""
from __future__ import annotations

import importlib.util
from pathlib import Path

from fastapi.testclient import TestClient

from neusolver import __version__
from neusolver.api.server import app
from neusolver.core.neural import (
    DEFAULT_BANDIT_PRIORS_PATH,
    ContextualBanditController,
    is_torch_available,
    load_default_calibrated_scorer,
)
from neusolver.verticals.evrp.io import load_problem
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig


def test_bandit_no_global_monkey_patch_and_explicit_priors():
    arms = ["cluster_route+tw_slack", "worst+regret_2", "unknown_arm"]

    cold = ContextualBanditController(arms, mode="thompson", seed=7, use_priors=False)
    assert cold.priors_loaded is False
    assert all(w == 1.0 for w in cold.weights)
    assert all(s.alpha == 1.0 and s.beta == 1.0 for s in cold.stats)

    if DEFAULT_BANDIT_PRIORS_PATH.is_file():
        warm = ContextualBanditController(arms, mode="thompson", seed=7, use_priors=True)
        assert warm.priors_loaded is True
        assert warm.weights[0] == 3.0
        assert warm.weights[2] == 1.0  # unknown arm untouched


def test_calibrated_scorer_safe_fallback_and_validation():
    scorer = load_default_calibrated_scorer(neural_weight=0.45, allow_fallback=True, seed=11)
    if is_torch_available():
        assert scorer.backend in {"torch-gnn", "physics-gnn"}
    else:
        assert scorer.trained is False
        assert scorer.backend == "physics-gnn"
        assert scorer.fallback_reason is not None

    try:
        SolverConfig(neural_weight=1.5)
        raise AssertionError("Expected ValueError for neural_weight > 1.0")
    except ValueError:
        pass


def test_solver_wires_gnn_and_bandit_metadata_honestly():
    demo = Path(__file__).resolve().parents[1] / "examples" / "evrptw_demo.json"
    problem = load_problem(str(demo))

    res_warm = EVRPTWSolver(
        problem,
        SolverConfig(iterations=15, seed=42, use_trained_gnn=True, use_bandit_priors=True),
    ).solve()
    assert res_warm.status == "FEASIBLE"
    assert res_warm.metadata["gnn_backend"] in {"torch-gnn", "physics-gnn"}
    assert res_warm.metadata["bandit_priors_loaded"] is DEFAULT_BANDIT_PRIORS_PATH.is_file()

    res_cold = EVRPTWSolver(
        problem,
        SolverConfig(iterations=15, seed=42, use_trained_gnn=False, use_bandit_priors=False),
    ).solve()
    assert res_cold.status == "FEASIBLE"
    assert res_cold.metadata["gnn_trained"] is False
    assert res_cold.metadata["bandit_priors_loaded"] is False


def test_unified_api_health_demo_and_root_shim():
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    body = h.json()
    assert body["version"] == __version__ == "0.8.0"
    for key in ("torch_available", "gnn_weights_available", "gnn_trained", "gnn_backend", "bandit_priors_available"):
        assert key in body

    d = client.get("/v1/demo?n_customers=8&iterations=20")
    assert d.status_code == 200
    db = d.json()
    assert db["audit_valid"] is True
    assert db["audit_violations"] == []

    shim_path = Path(__file__).resolve().parents[1] / "api_server.py"
    spec = importlib.util.spec_from_file_location("api_server_shim", shim_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.app is app
