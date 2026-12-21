"""Unified NeuSolver REST, SSE Streaming, Async Job, and WebSocket API."""
from __future__ import annotations

import asyncio
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import os

from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from neusolver import __version__
from neusolver.core.model import Model
from neusolver.core.neural import (
    DEFAULT_BANDIT_PRIORS_PATH,
    DEFAULT_GNN_V2_WEIGHTS_PATH,
    DEFAULT_GNN_V3_WEIGHTS_PATH,
    DEFAULT_GNN_WEIGHTS_PATH,
    is_torch_available,
    load_default_calibrated_scorer,
)
from neusolver.verticals.evrp._accel import BACKEND_NAME
from neusolver.verticals.evrp.auditor import audit_solution
from neusolver.verticals.evrp.benchmarks import make_synthetic_schneider_instance
from neusolver.verticals.evrp.io import problem_from_dict
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig

app = FastAPI(
    title="NeuSolver Optimization API",
    version=__version__,
    description="Neuro-Symbolic MILP core and Hybrid EVRPTW-NL solver with anytime streaming",
)

_cors_env = os.getenv("NEUSOLVER_CORS_ORIGINS", "").strip()
if _cors_env:
    _origins = [o.strip() for o in _cors_env.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

_DEFAULT_SCORER = load_default_calibrated_scorer(neural_weight=0.45, allow_fallback=True)

_EXECUTOR = ThreadPoolExecutor(max_workers=4)
_JOBS_LOCK = threading.Lock()
_JOBS: dict[str, dict[str, Any]] = {}


class MILPConstraint(BaseModel):
    coeffs: list[float]
    sense: Literal["<=", ">=", "=="]
    rhs: float


class MILPRequest(BaseModel):
    objective: list[float]
    sense: Literal["min", "max"] = "min"
    constraints: list[MILPConstraint] = Field(default_factory=list)
    lb: list[float] | None = None
    ub: list[float] | None = None
    vtypes: list[Literal["C", "I", "B"]] | None = None
    time_limit: float = Field(default=60.0, gt=0)
    mip_rel_gap: float | None = Field(default=None, ge=0)
    use_presolve: bool = False
    compute_dual_bound: bool = False
    backend: Literal["highs", "branch_and_cut"] = "highs"


class EVRPRequest(BaseModel):
    problem: dict
    iterations: int = Field(default=600, ge=0, le=100_000)
    seed: int = 17
    max_runtime_ms: float | None = Field(default=None, gt=0)
    target_gap_pct: float | None = Field(default=None, ge=0)
    use_neural_guidance: bool = True
    use_trained_gnn: bool = True
    neural_weight: float = Field(default=0.45, ge=0.0, le=1.0)
    use_bandit_priors: bool = True
    use_set_partitioning: bool = True
    acceptance: Literal["rrt", "sa"] = "rrt"
    bandit_mode: Literal["ucb1", "thompson", "roulette"] = "ucb1"


def _build_evrp_config(req: EVRPRequest) -> SolverConfig:
    return SolverConfig(
        iterations=req.iterations,
        seed=req.seed,
        max_runtime_ms=req.max_runtime_ms,
        target_gap_pct=req.target_gap_pct,
        use_neural_guidance=req.use_neural_guidance,
        use_trained_gnn=req.use_trained_gnn,
        neural_weight=req.neural_weight,
        use_bandit_priors=req.use_bandit_priors,
        use_set_partitioning=req.use_set_partitioning,
        acceptance=req.acceptance,
        bandit_mode=req.bandit_mode,
    )


def _format_evrp_payload(result: Any) -> dict[str, Any]:
    payload = result.to_dict()
    payload["platform"] = "NeuSolver"
    payload["engine"] = "NOVA Route / Hybrid Neuro-Symbolic ALNS + Set-Partitioning"
    payload["optimality_proven"] = bool(result.metadata.get("optimality_proven", False))
    return payload


@app.get("/health")
def health():
    return {
        "status": "ok",
        "platform": "NeuSolver",
        "version": __version__,
        "verticals": ["evrp"],
        "milp_backend": "scipy-highs",
        "accel_backend": BACKEND_NAME,
        "torch_available": is_torch_available(),
        "gnn_weights_available": DEFAULT_GNN_WEIGHTS_PATH.is_file(),
        "gnn_v2_weights_available": DEFAULT_GNN_V2_WEIGHTS_PATH.is_file(),
        "gnn_v3_weights_available": DEFAULT_GNN_V3_WEIGHTS_PATH.is_file(),
        "gnn_trained": bool(getattr(_DEFAULT_SCORER, "trained", False)),
        "gnn_backend": getattr(_DEFAULT_SCORER, "backend", "physics-gnn"),
        "bandit_priors_available": DEFAULT_BANDIT_PRIORS_PATH.is_file(),
        "features": ["sse_stream", "websocket_stream", "async_jobs", "gnn_guidance", "set_partitioning"],
    }


@app.post("/v1/solve_milp")
def solve_milp(req: MILPRequest):
    n = len(req.objective)
    if n == 0:
        raise HTTPException(422, "objective must contain at least one variable")
    lb = req.lb if req.lb is not None else [0.0] * n
    ub = req.ub if req.ub is not None else [float("inf")] * n
    vt = req.vtypes if req.vtypes is not None else ["C"] * n
    if not (len(lb) == len(ub) == len(vt) == n):
        raise HTTPException(422, "objective, lb, ub and vtypes lengths must match")
    m = Model("api_milp")
    for i in range(n):
        m.addVar(lb=float(lb[i]), ub=float(ub[i]), vtype=vt[i], name=f"x{i}")
    for con in req.constraints:
        if len(con.coeffs) != n:
            raise HTTPException(422, "each constraint coeffs length must equal number of variables")
        m.addConstr({i: a for i, a in enumerate(con.coeffs) if a}, con.sense, con.rhs)
    m.setObjective({i: a for i, a in enumerate(req.objective) if a}, req.sense)
    try:
        return m.optimize(
            req.time_limit,
            req.mip_rel_gap,
            use_presolve=req.use_presolve,
            compute_dual_bound=req.compute_dual_bound,
            backend=req.backend,
        )
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/v1/solve_evrp")
def solve_evrp(req: EVRPRequest):
    try:
        problem = problem_from_dict(req.problem)
        result = EVRPTWSolver(problem, _build_evrp_config(req)).solve()
        return _format_evrp_payload(result)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/v1/solve_evrp/stream")
async def solve_evrp_stream(req: EVRPRequest):
    """Server-Sent Events (SSE) endpoint streaming anytime incumbent/dual-bound telemetry."""
    try:
        problem = problem_from_dict(req.problem)
        config = _build_evrp_config(req)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc

    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    cancel_event = threading.Event()

    def run_solver() -> None:
        try:
            solver = EVRPTWSolver(problem, config)

            def on_progress(event: dict[str, Any]) -> None:
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", "data": event})

            result = solver.solve(on_progress=on_progress, cancel_event=cancel_event)
            loop.call_soon_threadsafe(
                queue.put_nowait, {"type": "result", "data": _format_evrp_payload(result)}
            )
        except Exception as exc:
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "data": {"message": str(exc)}})
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, None)

    _EXECUTOR.submit(run_solver)

    async def event_generator():
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                ev_type = item["type"]
                payload = json.dumps(item["data"], ensure_ascii=False)
                yield f"event: {ev_type}\ndata: {payload}\n\n"
        finally:
            cancel_event.set()

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.post("/v1/solve_evrp/async")
def solve_evrp_async(req: EVRPRequest):
    """Start an asynchronous EVRPTW solve job and return a job handle."""
    try:
        problem = problem_from_dict(req.problem)
        config = _build_evrp_config(req)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc)) from exc

    job_id = str(uuid.uuid4())
    cancel_event = threading.Event()
    with _JOBS_LOCK:
        _JOBS[job_id] = {
            "job_id": job_id,
            "status": "RUNNING",
            "cancel_event": cancel_event,
            "latest_telemetry": None,
            "result": None,
            "error": None,
        }

    def run_job() -> None:
        try:
            solver = EVRPTWSolver(problem, config)

            def on_progress(event: dict[str, Any]) -> None:
                with _JOBS_LOCK:
                    if job_id in _JOBS:
                        _JOBS[job_id]["latest_telemetry"] = event

            res = solver.solve(on_progress=on_progress, cancel_event=cancel_event)
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id]["result"] = _format_evrp_payload(res)
                    _JOBS[job_id]["status"] = "CANCELLED" if cancel_event.is_set() else "COMPLETED"
        except Exception as exc:
            with _JOBS_LOCK:
                if job_id in _JOBS:
                    _JOBS[job_id]["error"] = str(exc)
                    _JOBS[job_id]["status"] = "FAILED"

    _EXECUTOR.submit(run_job)
    return {"job_id": job_id, "status": "RUNNING"}


@app.get("/v1/jobs/{job_id}")
def get_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job_id: {job_id}")
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "latest_telemetry": job["latest_telemetry"],
            "result": job["result"],
            "error": job["error"],
        }


@app.post("/v1/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job_id: {job_id}")
        job["cancel_event"].set()
        if job["status"] == "RUNNING":
            job["status"] = "CANCELLING"
        return {"job_id": job_id, "status": job["status"]}


@app.websocket("/v1/ws/solve_evrp")
async def ws_solve_evrp(websocket: WebSocket):
    """WebSocket endpoint streaming anytime EVRPTW progress with live cancel support."""
    await websocket.accept()
    cancel_event = threading.Event()
    try:
        raw = await websocket.receive_json()
        req = EVRPRequest(**raw)
        problem = problem_from_dict(req.problem)
        config = _build_evrp_config(req)

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def run_solver() -> None:
            try:
                solver = EVRPTWSolver(problem, config)

                def on_progress(event: dict[str, Any]) -> None:
                    loop.call_soon_threadsafe(queue.put_nowait, {"type": "progress", "data": event})

                result = solver.solve(on_progress=on_progress, cancel_event=cancel_event)
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "result", "data": _format_evrp_payload(result)}
                )
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, {"type": "error", "data": {"message": str(exc)}})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        _EXECUTOR.submit(run_solver)

        while True:
            item = await queue.get()
            if item is None:
                break
            await websocket.send_json(item)
    except WebSocketDisconnect:
        cancel_event.set()
    except Exception as exc:
        await websocket.send_json({"type": "error", "data": {"message": str(exc)}})
    finally:
        cancel_event.set()


@app.get("/v1/demo")
def demo_evrp(
    n_customers: int = Query(default=20, ge=4, le=150),
    iterations: int = Query(default=60, ge=0, le=2000),
    seed: int = 2026,
    use_trained_gnn: bool = True,
    use_bandit_priors: bool = True,
):
    """Run a synthetic Schneider EVRPTW-NL instance and verify it with the first-principles auditor."""
    problem = make_synthetic_schneider_instance(
        n_customers=n_customers,
        n_stations=max(4, n_customers // 6),
        seed=seed,
    )
    cfg = SolverConfig(
        iterations=iterations,
        seed=seed,
        use_neural_guidance=True,
        use_trained_gnn=use_trained_gnn,
        use_bandit_priors=use_bandit_priors,
    )
    res = EVRPTWSolver(problem, cfg).solve()
    audit = audit_solution(problem, res)
    payload = _format_evrp_payload(res)
    payload["audit_valid"] = bool(audit.feasible)
    payload["audit_violations"] = list(audit.violations)
    return payload
