from __future__ import annotations

import argparse
import json
from pathlib import Path

from neusolver import __version__

from .io import load_problem
from .solver import EVRPTWSolver, SolverConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=f"NeuSolver {__version__} — NOVA Route EV fleet optimizer")
    parser.add_argument("--version", action="version", version=f"NeuSolver {__version__}")
    parser.add_argument("problem", type=Path, help="Path to a problem JSON file")
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, help="Write result JSON to this path")
    args = parser.parse_args()

    problem = load_problem(args.problem)
    result = EVRPTWSolver(problem, SolverConfig(iterations=args.iterations, seed=args.seed)).solve()
    rendered = json.dumps(result.to_dict(), indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
