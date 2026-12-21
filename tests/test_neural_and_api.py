from pathlib import Path

from fastapi.testclient import TestClient

from neusolver.api.server import app
from neusolver.core.neural import ContextualBanditController, GNNEdgeScorer, NeuralPredictor
from neusolver.verticals.evrp.evaluator import RouteEvaluator
from neusolver.verticals.evrp.io import load_problem

ROOT = Path(__file__).resolve().parents[1]


def test_gnn_edge_scorer_and_candidate_arcs():
    problem = load_problem(ROOT / "examples" / "evrptw_demo.json")
    ev = RouteEvaluator(problem)
    scorer = GNNEdgeScorer(hidden_dim=12, seed=7)
    probs = scorer.predict_edge_probabilities(problem, ev)
    n = len(ev.all_nodes)
    assert probs.shape == (n, n)
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    arcs = scorer.candidate_arcs(probs, top_k=4)
    assert len(arcs) == n
    assert all(len(a) == 4 for a in arcs)
    predictor = NeuralPredictor()
    assert predictor.ready is True


def test_contextual_bandit_ucb1_and_thompson():
    for mode in ("ucb1", "thompson", "roulette"):
        bandit = ContextualBanditController(["a", "b", "c"], mode=mode, seed=11)
        for _ in range(30):
            arm = bandit.select((0.2, 0.3, 0.5, 0.1))
            reward = 33.0 if arm == 1 else 2.0
            bandit.update(arm, reward)
        stats = bandit.summary()
        assert sum(s["pulls"] for s in stats.values()) == 30.0


def test_api_health_solve_and_sse_stream():
    client = TestClient(app)
    h = client.get("/health")
    assert h.status_code == 200
    assert "sse_stream" in h.json()["features"]

    import json
    problem_data = json.loads((ROOT / "examples" / "evrptw_demo.json").read_text(encoding="utf-8"))
    resp = client.post("/v1/solve_evrp", json={"problem": problem_data, "iterations": 30, "seed": 5})
    assert resp.status_code == 200
    assert resp.json()["status"] == "FEASIBLE"

    with client.stream(
        "POST", "/v1/solve_evrp/stream", json={"problem": problem_data, "iterations": 25, "seed": 5}
    ) as stream_resp:
        assert stream_resp.status_code == 200
        body = "".join(stream_resp.iter_text())
        assert "event: progress" in body
        assert "event: result" in body
