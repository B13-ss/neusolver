"""Backward-compatible entrypoint shim for NeuSolver's unified FastAPI server.

Prefer running:
    uvicorn neusolver.api.server:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from neusolver.api.server import app, health  # noqa: E402

__all__ = ["app", "health"]
