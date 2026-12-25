from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Node, Problem, Vehicle


def _node(data: dict[str, Any], default_kind: str) -> Node:
    fields = dict(data)
    fields.setdefault("kind", default_kind)
    return Node(**fields)


def load_problem(path: str | Path) -> Problem:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return problem_from_dict(data)


def problem_from_dict(data: dict[str, Any]) -> Problem:
    return Problem(
        depot=_node(data["depot"], "depot"),
        customers=tuple(_node(item, "customer") for item in data["customers"]),
        stations=tuple(_node(item, "station") for item in data.get("stations", [])),
        vehicles=tuple(Vehicle(**item) for item in data["vehicles"]),
        road_factor=float(data.get("road_factor", 1.15)),
    )
