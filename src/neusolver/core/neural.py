"""Neuro-Symbolic Learning-to-Optimize (L2O) intelligence layer for NeuSolver.

Provides:
- ``SpatialTemporalGraph``: heterogeneous graph representation of EVRPTW instances.
- ``GNNEdgeScorer``: lightweight edge-conditioned message-passing Graph Neural Network
  predicting an edge probability heatmap ``P[i, j]`` for warm-start construction,
  Granular Neighborhood pruning (top-K arcs), and biased ALNS repair.
- ``ContextualBanditController``: UCB1 / Thompson Sampling contextual bandit for dynamic
  Destroy/Repair operator-pair selection based on search-state features.
- Backward-compatible ``NeuralGuidanceStatus`` and ``NeuralPredictor``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class NeuralGuidanceStatus:
    available: bool
    trained: bool = False
    message: str = "Physics-calibrated GNN edge scorer and contextual bandit active."


@dataclass(slots=True)
class SpatialTemporalGraph:
    """Heterogeneous graph representation of an EVRPTW instance.

    Node ordering matches ``[depot, customers..., stations...]``.
    """

    node_features: np.ndarray  # (N, 7): [x_norm, y_norm, demand_norm, ready_norm, due_norm, service_norm, kind_id]
    edge_features: np.ndarray  # (N, N, 4): [dist_norm, time_norm, energy_norm, tw_compat]
    node_types: np.ndarray  # (N,) int32: 0=depot, 1=customer, 2=station
    num_customers: int
    num_stations: int


def build_spatial_temporal_graph(problem: Any, evaluator: Any) -> SpatialTemporalGraph:
    """Construct normalized node and edge feature tensors from an EVRP Problem."""
    n = len(evaluator.all_nodes)
    dist = evaluator.dist_matrix
    max_dist = max(float(np.max(dist)), 1.0)
    coords = np.stack([evaluator.x_arr, evaluator.y_arr], axis=1)
    span = max(float(np.max(np.abs(coords))), 1.0)

    v0 = problem.vehicles[0]
    speed_kmpm = v0.speed_kmph / 60.0
    max_time = max(
        float(v0.max_route_minutes) if np.isfinite(v0.max_route_minutes) else 0.0,
        float(np.max(np.where(np.isfinite(evaluator.due_arr), evaluator.due_arr, 0.0))),
        max_dist / max(speed_kmpm, 1e-6),
        1.0,
    )
    usable_kwh = max(v0.battery_kwh - v0.reserve_kwh, 1e-6)

    node_types = np.zeros(n, dtype=np.int32)
    node_features = np.zeros((n, 7), dtype=np.float64)
    for i, node in enumerate(evaluator.all_nodes):
        kind_code = 0 if node.kind == "depot" else (1 if node.kind == "customer" else 2)
        node_types[i] = kind_code
        due_val = node.due_time if np.isfinite(node.due_time) else max_time
        node_features[i] = (
            node.x / span,
            node.y / span,
            node.demand / max(v0.capacity, 1e-6),
            node.ready_time / max_time,
            due_val / max_time,
            node.service_minutes / max_time,
            kind_code / 2.0,
        )

    time_mat = dist / max(speed_kmpm, 1e-6)
    energy_mat = dist * v0.consumption_kwh_per_km

    # Time-window compatibility: slack = due_j - (ready_i + service_i + travel_ij)
    ready_i = evaluator.ready_arr[:, None]
    service_i = evaluator.service_arr[:, None]
    due_j = np.where(np.isfinite(evaluator.due_arr), evaluator.due_arr, max_time)[None, :]
    tw_slack = due_j - (ready_i + service_i + time_mat)
    tw_compat = np.clip(tw_slack / max_time, -1.0, 1.0)
    # Tight penalty when i->j is hard time-window infeasible
    tw_compat = np.where(tw_slack < -1e-6, -1.0, tw_compat)

    edge_features = np.stack(
        [
            dist / max_dist,
            time_mat / max_time,
            energy_mat / usable_kwh,
            tw_compat,
        ],
        axis=-1,
    )
    return SpatialTemporalGraph(
        node_features=np.ascontiguousarray(node_features, dtype=np.float64),
        edge_features=np.ascontiguousarray(edge_features, dtype=np.float64),
        node_types=node_types,
        num_customers=len(problem.customers),
        num_stations=len(problem.stations),
    )


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _layer_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


class GNNEdgeScorer:
    """Edge-conditioned message-passing GNN producing EVRPTW arc probability heatmaps.

    Combines 2 layers of residual edge-gated graph attention message passing with a
    physics-informed spatio-temporal prior (distance decay, time-window compatibility,
    and energy feasibility). Supports weight persistence via NumPy ``.npz`` files.
    """

    def __init__(self, hidden_dim: int = 16, seed: int = 42, model_path: str | None = None):
        self.hidden_dim = hidden_dim
        self.trained = False
        self.model_path = model_path
        rng = np.random.default_rng(seed)

        if model_path and Path(model_path).exists():
            self.load_weights(model_path)
        else:
            # Xavier/He initialization for deterministic, well-conditioned embeddings.
            self.W_node_in = rng.normal(0.0, np.sqrt(2.0 / 7), (7, hidden_dim))
            self.W_edge_in = rng.normal(0.0, np.sqrt(2.0 / 4), (4, hidden_dim))
            self.W_msg_1 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, hidden_dim))
            self.W_gate_1 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, hidden_dim))
            self.W_msg_2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, hidden_dim))
            self.W_gate_2 = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), (hidden_dim, hidden_dim))
            self.W_edge_out = rng.normal(0.0, np.sqrt(1.0 / (2 * hidden_dim)), (2 * hidden_dim + 4, 1))
            # Physics-informed logit bias weights on [dist_norm, time_norm, energy_norm, tw_compat]
            self.physics_weights = np.array([-3.2, -1.6, -1.4, 2.2], dtype=np.float64)
            self.bias_out = 0.0

    def save_weights(self, path: str | Path) -> None:
        np.savez(
            Path(path),
            W_node_in=self.W_node_in,
            W_edge_in=self.W_edge_in,
            W_msg_1=self.W_msg_1,
            W_gate_1=self.W_gate_1,
            W_msg_2=self.W_msg_2,
            W_gate_2=self.W_gate_2,
            W_edge_out=self.W_edge_out,
            physics_weights=self.physics_weights,
            bias_out=np.array([self.bias_out], dtype=np.float64),
            trained=np.array([1 if self.trained else 0], dtype=np.int32),
        )

    def load_weights(self, path: str | Path) -> None:
        data = np.load(Path(path))
        self.W_node_in = data["W_node_in"]
        self.W_edge_in = data["W_edge_in"]
        self.W_msg_1 = data["W_msg_1"]
        self.W_gate_1 = data["W_gate_1"]
        self.W_msg_2 = data["W_msg_2"]
        self.W_gate_2 = data["W_gate_2"]
        self.W_edge_out = data["W_edge_out"]
        self.physics_weights = data["physics_weights"]
        self.bias_out = float(data["bias_out"][0])
        self.trained = bool(int(data["trained"][0]))

    def forward_logits(self, graph: SpatialTemporalGraph) -> np.ndarray:
        """Compute raw edge score logits ``(N, N)`` via 2-layer message passing."""
        h = _layer_norm(np.tanh(graph.node_features @ self.W_node_in))  # (N, H)
        e = np.tanh(graph.edge_features @ self.W_edge_in)  # (N, N, H)

        # Layer 1: Edge-gated message passing
        n = h.shape[0]
        if n <= 300:
            gate_1 = _sigmoid(e @ self.W_gate_1)  # (N, N, H)
            msg_1 = np.mean(gate_1 * (h[None, :, :] @ self.W_msg_1), axis=1)
        else:
            # Memory-lean row-batched pass for large instances (500+ nodes)
            h_proj = h @ self.W_msg_1
            msg_1 = np.zeros_like(h)
            for i in range(n):
                g_i = _sigmoid(e[i] @ self.W_gate_1)
                msg_1[i] = np.mean(g_i * h_proj, axis=0)
        h = _layer_norm(h + np.tanh(msg_1))

        # Layer 2
        if n <= 300:
            gate_2 = _sigmoid(e @ self.W_gate_2)
            msg_2 = np.mean(gate_2 * (h[None, :, :] @ self.W_msg_2), axis=1)
        else:
            h_proj = h @ self.W_msg_2
            msg_2 = np.zeros_like(h)
            for i in range(n):
                g_i = _sigmoid(e[i] @ self.W_gate_2)
                msg_2[i] = np.mean(g_i * h_proj, axis=0)
        h = _layer_norm(h + np.tanh(msg_2))

        # Physics-informed structural prior (always dominant when untrained)
        physics_logits = np.tensordot(graph.edge_features, self.physics_weights, axes=([-1], [0]))

        # Learned residual GNN correction (scaled softly before supervised fine-tuning)
        gnn_scale = 1.0 if self.trained else 0.15
        w_src = self.W_edge_out[: self.hidden_dim, 0]
        w_dst = self.W_edge_out[self.hidden_dim : 2 * self.hidden_dim, 0]
        src_score = h @ w_src
        dst_score = h @ w_dst
        gnn_logits = src_score[:, None] + dst_score[None, :] + self.bias_out

        logits = physics_logits + gnn_scale * gnn_logits
        np.fill_diagonal(logits, -30.0)
        return logits

    def predict_edge_probabilities(self, problem: Any, evaluator: Any) -> np.ndarray:
        """Return edge probability heatmap ``P[i, j] in [0, 1]`` for all nodes."""
        graph = build_spatial_temporal_graph(problem, evaluator)
        logits = self.forward_logits(graph)
        probs = _sigmoid(logits)
        # Hard-suppress strictly TW-infeasible arcs
        tw_compat = graph.edge_features[:, :, 3]
        probs = np.where(tw_compat <= -0.999, probs * 0.01, probs)
        np.fill_diagonal(probs, 0.0)
        return np.ascontiguousarray(probs, dtype=np.float64)

    def candidate_arcs(self, prob_matrix: np.ndarray, top_k: int = 12) -> list[np.ndarray]:
        """Extract top-K highest-probability outgoing arcs per node (Granular Neighborhoods)."""
        n = prob_matrix.shape[0]
        k = max(1, min(top_k, n - 1))
        result: list[np.ndarray] = []
        for i in range(n):
            row = prob_matrix[i]
            if k >= n - 1:
                order = np.argsort(-row)
                order = order[order != i]
            else:
                idx = np.argpartition(-row, k)[:k]
                order = idx[np.argsort(-row[idx])]
            result.append(np.ascontiguousarray(order, dtype=np.int32))
        return result


@dataclass(slots=True)
class BanditArmStats:
    pulls: int = 0
    reward_sum: float = 0.0
    reward_sq_sum: float = 0.0
    # Contextual linear weights (ridge-regularized) over 4 state features
    alpha: float = 1.0
    beta: float = 1.0


class ContextualBanditController:
    """UCB1 / Thompson Sampling controller for dynamic ALNS operator-pair selection.

    State feature vector:
        ``[normalized_gap, stagnation_ratio, fleet_utilization, soc_tightness]``
    """

    def __init__(
        self,
        arms: list[str],
        mode: str = "ucb1",
        exploration_c: float = 1.414,
        seed: int = 17,
        use_priors: bool = False,
        priors_path: str | Path | None = None,
    ):
        if not arms:
            raise ValueError("arms must not be empty")
        if mode not in {"ucb1", "thompson", "roulette"}:
            raise ValueError("mode must be 'ucb1', 'thompson', or 'roulette'")
        self.arms = list(arms)
        self.mode = mode
        self.exploration_c = exploration_c
        self.rng = np.random.default_rng(seed)
        self.stats: list[BanditArmStats] = [BanditArmStats() for _ in arms]
        self.total_pulls = 0
        self.weights = np.ones(len(arms), dtype=np.float64)
        self.scores = np.zeros(len(arms), dtype=np.float64)
        self.counts = np.zeros(len(arms), dtype=np.int32)
        self._last_context = np.zeros(4, dtype=np.float64)
        self.priors_loaded = False
        if use_priors:
            self.priors_loaded = self.load_priors(priors_path)

    def load_priors(self, priors_path: str | Path | None = None) -> bool:
        """Load offline operator-pair priors into weights and Beta(alpha, beta) stats."""
        path = Path(priors_path) if priors_path is not None else DEFAULT_BANDIT_PRIORS_PATH
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in bandit priors file: {path}")
        applied = 0
        for idx, arm_name in enumerate(self.arms):
            entry = data.get(arm_name)
            if not isinstance(entry, dict):
                continue
            w = float(entry.get("weight", 1.0))
            a = float(entry.get("alpha", 1.0))
            b = float(entry.get("beta", 1.0))
            if w > 0.0 and np.isfinite(w):
                self.weights[idx] = w
            if idx < len(self.stats):
                if a > 0.0 and np.isfinite(a):
                    self.stats[idx].alpha = a
                if b > 0.0 and np.isfinite(b):
                    self.stats[idx].beta = b
            applied += 1
        return applied > 0

    def select(self, context: tuple[float, float, float, float] | np.ndarray | None = None) -> int:
        """Select an arm index using the configured bandit policy."""
        if context is not None:
            self._last_context = np.asarray(context, dtype=np.float64)
        n = len(self.arms)

        if self.mode == "roulette":
            probs = self.weights / max(float(np.sum(self.weights)), 1e-12)
            return int(self.rng.choice(n, p=probs))

        if self.mode == "thompson":
            # Beta-Bernoulli Thompson Sampling with slight context bonus for exploration on stagnation.
            stag_boost = float(np.clip(self._last_context[1], 0.0, 1.0)) * 0.15
            samples = np.array(
                [self.rng.beta(s.alpha + stag_boost, s.beta) for s in self.stats],
                dtype=np.float64,
            )
            return int(np.argmax(samples))

        # Default: UCB1 with context-adaptive exploration bonus when stagnating.
        for i, s in enumerate(self.stats):
            if s.pulls == 0:
                return i
        stag_ratio = float(np.clip(self._last_context[1], 0.0, 1.0))
        c_eff = self.exploration_c * (1.0 + 0.5 * stag_ratio)
        log_t = np.log(max(self.total_pulls, 2))
        ucb_vals = np.array(
            [(s.reward_sum / s.pulls) + c_eff * np.sqrt(log_t / s.pulls) for s in self.stats],
            dtype=np.float64,
        )
        return int(np.argmax(ucb_vals))

    def update(self, arm_idx: int, reward: float, reaction_factor: float = 0.25) -> None:
        """Update arm statistics and roulette weights after observing an iteration reward."""
        s = self.stats[arm_idx]
        s.pulls += 1
        self.total_pulls += 1
        norm_r = float(np.clip(reward / 33.0, 0.0, 1.0))
        s.reward_sum += norm_r
        s.reward_sq_sum += norm_r * norm_r
        # Soft exponential forgetting keeps Beta posterior responsive across search phases.
        s.alpha = 0.99 * s.alpha + norm_r
        s.beta = 0.99 * s.beta + (1.0 - norm_r)

        self.scores[arm_idx] += reward
        self.counts[arm_idx] += 1
        # Classic ALNS reaction-factor weight update
        if self.counts[arm_idx] > 0:
            avg_score = self.scores[arm_idx] / self.counts[arm_idx]
            self.weights[arm_idx] = max(
                0.1,
                (1.0 - reaction_factor) * self.weights[arm_idx] + reaction_factor * avg_score,
            )

    def summary(self) -> dict[str, dict[str, float]]:
        return {
            arm: {
                "pulls": float(s.pulls),
                "mean_reward": round(s.reward_sum / s.pulls, 4) if s.pulls else 0.0,
                "weight": round(float(self.weights[i]), 4),
            }
            for i, (arm, s) in enumerate(zip(self.arms, self.stats))
        }


class NeuralPredictor:
    """Backward-compatible wrapper exposing the active ``GNNEdgeScorer``."""

    def __init__(self, model_path: str | None = None):
        self.model_path = model_path
        self.scorer = GNNEdgeScorer(model_path=model_path)
        self.ready = True
        self.status = NeuralGuidanceStatus(
            available=True,
            trained=self.scorer.trained,
            message=(
                "Loaded trained GNN edge scorer."
                if self.scorer.trained
                else "Active physics-calibrated GNN edge scorer + contextual bandit (zero-shot mode)."
            ),
        )

    def predict(self, features: np.ndarray | SpatialTemporalGraph) -> np.ndarray:
        if isinstance(features, SpatialTemporalGraph):
            return _sigmoid(self.scorer.forward_logits(features))
        arr = np.asarray(features, dtype=np.float64)
        return _sigmoid(arr)


_logger = logging.getLogger(__name__)

DEFAULT_GNN_V2_WEIGHTS_PATH = (
    Path(__file__).resolve().parents[1] / "learning" / "nale" / "weights" / "gnn_edge_scorer_v2.pt"
)
DEFAULT_GNN_V3_WEIGHTS_PATH = (
    Path(__file__).resolve().parents[1] / "learning" / "nale" / "weights" / "gnn_edge_scorer_v3_600.pt"
)
DEFAULT_GNN_WEIGHTS_PATH = (
    DEFAULT_GNN_V3_WEIGHTS_PATH if DEFAULT_GNN_V3_WEIGHTS_PATH.is_file() else DEFAULT_GNN_V2_WEIGHTS_PATH
)
DEFAULT_BANDIT_PRIORS_PATH = (
    Path(__file__).resolve().parents[1] / "learning" / "nale" / "weights" / "bandit_priors.json"
)


def is_torch_available() -> bool:
    """Return True if PyTorch is importable in the current environment."""
    return importlib.util.find_spec("torch") is not None


class CalibratedTorchEdgeScorer(GNNEdgeScorer):
    """Production NeuroLKH-style calibrated GNN scorer for NeuSolver.

    Safely loads checkpoints using ``weights_only=True`` by default to prevent
    arbitrary pickle execution on untrusted files.
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        neural_weight: float = 0.45,
        allow_unsafe_pickle: bool = False,
        **kwargs: Any,
    ):
        if not (0.0 <= neural_weight <= 1.0):
            raise ValueError(f"neural_weight must be in [0.0, 1.0], got {neural_weight}")
        super().__init__(**kwargs)
        if not is_torch_available():
            raise ImportError(
                "PyTorch is required for CalibratedTorchEdgeScorer. "
                "Install with: pip install 'neusolver[neural]'"
            )
        ckpt_file = Path(ckpt_path)
        if not ckpt_file.is_file():
            raise FileNotFoundError(f"GNN checkpoint not found: {ckpt_file}")

        import torch
        import torch.nn as nn

        self._torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        try:
            ckpt = torch.load(ckpt_file, map_location=self.device, weights_only=True)
        except Exception as exc:
            if not allow_unsafe_pickle:
                raise RuntimeError(
                    f"Refusing to load checkpoint {ckpt_file} with weights_only=False. "
                    "Re-save checkpoint as pure state_dict + primitive config, or pass "
                    "allow_unsafe_pickle=True only for trusted local files."
                ) from exc
            _logger.warning("Loading trusted checkpoint with weights_only=False: %s", ckpt_file)
            ckpt = torch.load(ckpt_file, map_location=self.device, weights_only=False)

        cfg = ckpt["config"]
        self.in_edge_dim = int(cfg["in_edge_dim"])
        self.feature_names = list(cfg.get("feature_names", []))
        h_dim, n_layers, drop = cfg["hidden_dim"], cfg["num_layers"], cfg["dropout"]
        self.edge_enc = nn.Sequential(
            nn.Linear(cfg["in_edge_dim"], h_dim), nn.LayerNorm(h_dim), nn.GELU()
        ).to(self.device)
        self.mp_layers = nn.ModuleList([
            nn.ModuleDict({
                "msg": nn.Sequential(
                    nn.Linear(h_dim * 3, h_dim), nn.LayerNorm(h_dim), nn.GELU(), nn.Dropout(drop)
                ),
                "node": nn.Sequential(
                    nn.Linear(h_dim * 2, h_dim), nn.LayerNorm(h_dim), nn.GELU()
                ),
                "edge": nn.Sequential(
                    nn.Linear(h_dim * 3, h_dim), nn.LayerNorm(h_dim), nn.GELU()
                ),
            }) for _ in range(n_layers)
        ]).to(self.device)
        self.head = nn.Sequential(
            nn.Linear(h_dim * 3, h_dim), nn.GELU(), nn.Dropout(drop), nn.Linear(h_dim, 1)
        ).to(self.device)

        sd = ckpt["model_state_dict"]
        self.edge_enc.load_state_dict(
            {k.replace("edge_encoder.", ""): v for k, v in sd.items() if k.startswith("edge_encoder.")}
        )
        for idx, layer in enumerate(self.mp_layers):
            layer["msg"].load_state_dict(
                {k.replace(f"layers.{idx}.msg_mlp.", ""): v for k, v in sd.items() if k.startswith(f"layers.{idx}.msg_mlp.")}
            )
            layer["node"].load_state_dict(
                {k.replace(f"layers.{idx}.node_update.", ""): v for k, v in sd.items() if k.startswith(f"layers.{idx}.node_update.")}
            )
            layer["edge"].load_state_dict(
                {k.replace(f"layers.{idx}.edge_update.", ""): v for k, v in sd.items() if k.startswith(f"layers.{idx}.edge_update.")}
            )
        self.head.load_state_dict(
            {k.replace("classifier.", ""): v for k, v in sd.items() if k.startswith("classifier.")}
        )

        self.edge_enc.eval()
        self.mp_layers.eval()
        self.head.eval()
        self.neural_weight = float(neural_weight)
        self.trained = True
        self.backend = "torch-gnn"
        self.fallback_reason: str | None = None

    def predict_edge_probabilities(
        self,
        problem: Any,
        evaluator: Any,
        terrain_overlay: Any | None = None,
    ) -> np.ndarray:
        torch = self._torch
        graph = build_spatial_temporal_graph(problem, evaluator)
        n = graph.edge_features.shape[0]
        phys_logits = self.forward_logits(graph)

        blocked_mask = np.eye(n, dtype=bool)
        if self.in_edge_dim == 10:
            from neusolver.verticals.evrp.terrain import build_terrain_edge_features
            edge_feats, node_types, blocked_mask = build_terrain_edge_features(
                problem, evaluator, overlay=terrain_overlay
            )
        else:
            edge_feats = graph.edge_features
            node_types = graph.node_types

        u_np, v_np = np.where(~blocked_mask)
        if len(u_np) == 0:
            return np.zeros((n, n), dtype=np.float64)
        with torch.no_grad():
            u = torch.tensor(u_np, dtype=torch.long, device=self.device)
            v = torch.tensor(v_np, dtype=torch.long, device=self.device)
            h_edge = self.edge_enc(
                torch.tensor(edge_feats[u_np, v_np], dtype=torch.float32, device=self.device)
            )
            h_node = torch.zeros((n, h_edge.size(-1)), device=self.device)
            deg = torch.zeros((n, 1), device=self.device)
            h_node.index_add_(0, u, h_edge)
            h_node.index_add_(0, v, h_edge)
            ones = torch.ones((u.size(0), 1), device=self.device)
            deg.index_add_(0, u, ones)
            deg.index_add_(0, v, ones)
            h_node = h_node / deg.clamp(min=1.0)
            for layer in self.mp_layers:
                msgs = layer["msg"](torch.cat([h_node[u], h_node[v], h_edge], dim=-1))
                agg = torch.zeros_like(h_node)
                agg.index_add_(0, v, msgs)
                agg.index_add_(0, u, msgs)
                h_node = h_node + layer["node"](torch.cat([h_node, agg], dim=-1))
                h_edge = h_edge + layer["edge"](torch.cat([h_node[u], h_node[v], h_edge], dim=-1))
            gnn_flat = (
                self.head(torch.cat([h_node[u], h_node[v], h_edge], dim=-1))
                .squeeze(-1)
                .cpu()
                .numpy()
            )

        gnn_logits = np.full((n, n), -30.0, dtype=np.float64)
        gnn_logits[u_np, v_np] = gnn_flat
        mask = ~np.eye(n, dtype=bool)
        gnn_std = max(float(gnn_logits[mask].std()), 1e-6)
        phys_std = max(float(phys_logits[mask].std()), 1e-6)
        gnn_aligned = ((gnn_logits - gnn_logits[mask].mean()) / gnn_std) * phys_std + phys_logits[mask].mean()
        blended = (1.0 - self.neural_weight) * phys_logits + self.neural_weight * gnn_aligned
        blended = np.where((node_types != 1)[None, :], np.maximum(blended, phys_logits), blended)
        np.fill_diagonal(blended, -30.0)
        probs = _sigmoid(blended)
        probs = np.where(edge_feats[:, :, 3] <= -1.0 + 1e-6, 0.0, probs)
        return np.where(blocked_mask, 0.0, probs)


def load_default_calibrated_scorer(
    neural_weight: float = 0.45,
    ckpt_path: str | Path | None = None,
    model_version: str = "v3",
    allow_fallback: bool = True,
    allow_unsafe_pickle: bool = False,
    seed: int = 17,
    **kwargs: Any,
) -> GNNEdgeScorer:
    """Load the trained PyTorch GNN scorer (v3 terrain-aware default, v2 fallback), or physics GNN."""
    if ckpt_path is not None:
        target = Path(ckpt_path)
    elif model_version == "v2":
        target = DEFAULT_GNN_V2_WEIGHTS_PATH
    else:
        target = DEFAULT_GNN_V3_WEIGHTS_PATH if DEFAULT_GNN_V3_WEIGHTS_PATH.is_file() else DEFAULT_GNN_V2_WEIGHTS_PATH
    try:
        return CalibratedTorchEdgeScorer(
            target,
            neural_weight=neural_weight,
            allow_unsafe_pickle=allow_unsafe_pickle,
            seed=seed,
            **kwargs,
        )
    except Exception as exc:
        if not allow_fallback:
            raise
        reason = f"{type(exc).__name__}: {exc}"
        _logger.info("Using physics-calibrated GNNEdgeScorer fallback (%s)", reason)
        fallback = GNNEdgeScorer(seed=seed, **kwargs)
        fallback.backend = "physics-gnn"
        fallback.fallback_reason = reason
        return fallback
