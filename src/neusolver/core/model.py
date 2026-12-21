"""General-purpose MILP modeling and optimization engine for NeuSolver.

Features:
- Solver-independent modeling facade (``Variable``, ``Model``).
- Presolve & problem reduction (singleton row/column elimination, bound tightening,
  dominated/redundant constraint removal, and binary probing).
- Branch-and-Cut engine with minimal knapsack cover cuts, Gomory Mixed-Integer (GMI)
  cut generation, strong/pseudocost branching, and HiGHS LP relaxations.
- Lagrangian dual bounding via subgradient optimization with Polyak step sizes.
- High-speed default backend via ``scipy.optimize.milp`` / HiGHS.
"""
from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Variable:
    index: int
    name: str


@dataclass(slots=True)
class PresolveReport:
    original_vars: int
    original_constrs: int
    fixed_vars: int
    tightened_bounds: int
    removed_constrs: int
    probed_fixings: int
    infeasible: bool = False
    reason: str | None = None


@dataclass(slots=True)
class Cut:
    coeffs: dict[int, float]
    rhs: float
    kind: str  # "cover" | "gmi"


class Model:
    def __init__(self, name: str = "NeuSolverModel"):
        self.name = name
        self._vars: list[dict[str, Any]] = []
        self._constraints: list[tuple[dict[int, float], str, float, str]] = []
        self._objective: dict[int, float] = {}
        self._sense = "min"

    def addVar(
        self, lb: float = 0.0, ub: float = np.inf, vtype: str = "C", name: str | None = None
    ) -> Variable:
        vtype = vtype.upper()
        if vtype not in {"C", "I", "B"}:
            raise ValueError("vtype must be C, I, or B")
        if lb > ub:
            raise ValueError("lower bound exceeds upper bound")
        if vtype == "B":
            lb, ub = max(0.0, lb), min(1.0, ub)
        idx = len(self._vars)
        var_name = name or f"x{idx}"
        self._vars.append({"lb": float(lb), "ub": float(ub), "vtype": vtype, "name": var_name})
        return Variable(idx, var_name)

    def addVars(
        self, count: int, lb: float = 0.0, ub: float = np.inf, vtype: str = "C", name: str = "x"
    ) -> list[Variable]:
        return [self.addVar(lb, ub, vtype, f"{name}_{i}") for i in range(count)]

    def addConstr(self, expr: dict, sense: str, rhs: float, name: str | None = None) -> None:
        sense = sense.strip()
        if sense not in {"<=", ">=", "=="}:
            raise ValueError("sense must be <=, >=, or ==")
        normalized: dict[int, float] = {}
        for key, value in expr.items():
            idx = key.index if isinstance(key, Variable) else int(key)
            if idx < 0 or idx >= len(self._vars):
                raise IndexError(f"unknown variable index: {idx}")
            if value:
                normalized[idx] = normalized.get(idx, 0.0) + float(value)
        self._constraints.append((normalized, sense, float(rhs), name or f"c{len(self._constraints)}"))

    def setObjective(self, expr: dict, sense: str = "min") -> None:
        sense = sense.lower()
        if sense not in {"min", "max"}:
            raise ValueError("objective sense must be min or max")
        normalized: dict[int, float] = {}
        for key, value in expr.items():
            idx = key.index if isinstance(key, Variable) else int(key)
            if idx < 0 or idx >= len(self._vars):
                raise IndexError(f"unknown variable index: {idx}")
            normalized[idx] = float(value)
        self._objective, self._sense = normalized, sense

    def _to_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Any, np.ndarray, np.ndarray]:
        from scipy.sparse import lil_matrix

        n = len(self._vars)
        c = np.zeros(n, dtype=np.float64)
        for idx, coef in self._objective.items():
            c[idx] = coef
        if self._sense == "max":
            c = -c

        m = len(self._constraints)
        A = lil_matrix((m, n), dtype=np.float64)
        lower = np.full(m, -np.inf, dtype=np.float64)
        upper = np.full(m, np.inf, dtype=np.float64)
        for row, (expr, sense, rhs, _) in enumerate(self._constraints):
            for idx, coef in expr.items():
                A[row, idx] = coef
            if sense in {">=", "=="}:
                lower[row] = rhs
            if sense in {"<=", "=="}:
                upper[row] = rhs

        lb = np.array([v["lb"] for v in self._vars], dtype=np.float64)
        ub = np.array([v["ub"] for v in self._vars], dtype=np.float64)
        integrality = np.array([0 if v["vtype"] == "C" else 1 for v in self._vars], dtype=np.int32)
        vtypes = np.array([v["vtype"] for v in self._vars])
        return c, lb, ub, integrality, vtypes, A.tocsr(), lower, upper

    # ------------------------------------------------------------------
    # Presolve & Problem Reduction
    # ------------------------------------------------------------------
    def presolve(self, enable_probing: bool = True, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray, list[int], PresolveReport]:
        """Run singleton elimination, bound tightening, redundancy removal, and binary probing.

        Returns ``(lb_new, ub_new, active_row_indices, report)``.
        Does not mutate the original model definition so repeated solves remain consistent.
        """
        n = len(self._vars)
        m = len(self._constraints)
        lb = np.array([v["lb"] for v in self._vars], dtype=np.float64)
        ub = np.array([v["ub"] for v in self._vars], dtype=np.float64)
        vtypes = [v["vtype"] for v in self._vars]
        c = np.zeros(n, dtype=np.float64)
        for idx, coef in self._objective.items():
            c[idx] = coef if self._sense == "min" else -coef

        tightened = 0
        fixed = 0
        probed = 0
        active_rows = list(range(m))
        removed_rows = 0

        # Pass 1: Singleton row elimination & activity-based bound tightening
        changed = True
        rounds = 0
        while changed and rounds < 5:
            changed = False
            rounds += 1
            next_active: list[int] = []
            for r_idx in active_rows:
                expr, sense, rhs, _ = self._constraints[r_idx]
                nz = {i: a for i, a in expr.items() if abs(a) > tol}
                if not nz:
                    if (sense == "<=" and 0.0 > rhs + tol) or (sense == ">=" and 0.0 < rhs - tol) or (sense == "==" and abs(rhs) > tol):
                        return lb, ub, [], PresolveReport(n, m, fixed, tightened, removed_rows, probed, True, f"empty row {r_idx} infeasible")
                    removed_rows += 1
                    continue

                if len(nz) == 1:
                    (var_i, a), = nz.items()
                    bound = rhs / a
                    eff_sense = sense
                    if a < 0:
                        eff_sense = {"<=": ">=", ">=": "<=", "==": "=="}[sense]
                    old_lb, old_ub = lb[var_i], ub[var_i]
                    if eff_sense in {">=", "=="}:
                        new_lb = math.ceil(bound - tol) if vtypes[var_i] != "C" else bound
                        lb[var_i] = max(lb[var_i], new_lb)
                    if eff_sense in {"<=", "=="}:
                        new_ub = math.floor(bound + tol) if vtypes[var_i] != "C" else bound
                        ub[var_i] = min(ub[var_i], new_ub)
                    if lb[var_i] > ub[var_i] + tol:
                        return lb, ub, [], PresolveReport(n, m, fixed, tightened, removed_rows, probed, True, f"singleton row {r_idx} infeasible")
                    if lb[var_i] > old_lb + tol or ub[var_i] < old_ub - tol:
                        tightened += 1
                        changed = True
                    removed_rows += 1
                    continue

                # Compute min/max activity for redundancy detection & bound propagation
                min_act = 0.0
                max_act = 0.0
                for i, a in nz.items():
                    if a > 0:
                        min_act += a * lb[i]
                        max_act += a * ub[i]
                    else:
                        min_act += a * ub[i]
                        max_act += a * lb[i]

                if sense == "<=" and max_act <= rhs + tol:
                    removed_rows += 1
                    continue
                if sense == ">=" and min_act >= rhs - tol:
                    removed_rows += 1
                    continue
                if sense == "<=" and min_act > rhs + tol:
                    return lb, ub, [], PresolveReport(n, m, fixed, tightened, removed_rows, probed, True, f"row {r_idx} min activity exceeds rhs")
                if sense == ">=" and max_act < rhs - tol:
                    return lb, ub, [], PresolveReport(n, m, fixed, tightened, removed_rows, probed, True, f"row {r_idx} max activity below rhs")

                # Propagate implied bounds from finite activity
                if sense in {"<=", "=="} and math.isfinite(min_act):
                    for i, a in nz.items():
                        other_min = min_act - (a * lb[i] if a > 0 else a * ub[i])
                        if math.isfinite(other_min):
                            cand = (rhs - other_min) / a
                            if a > 0 and cand < ub[i] - tol:
                                ub[i] = math.floor(cand + tol) if vtypes[i] != "C" else cand
                                tightened += 1
                                changed = True
                            elif a < 0 and cand > lb[i] + tol:
                                lb[i] = math.ceil(cand - tol) if vtypes[i] != "C" else cand
                                tightened += 1
                                changed = True

                next_active.append(r_idx)
            active_rows = next_active

        # Pass 2: Singleton column dual fixing (variables appearing in 0 active constraints)
        col_counts = np.zeros(n, dtype=np.int32)
        for r_idx in active_rows:
            for i in self._constraints[r_idx][0]:
                col_counts[i] += 1
        for i in range(n):
            if col_counts[i] == 0 and ub[i] > lb[i] + tol:
                if c[i] > tol and math.isfinite(lb[i]):
                    ub[i] = lb[i]
                    fixed += 1
                elif c[i] < -tol and math.isfinite(ub[i]):
                    lb[i] = ub[i]
                    fixed += 1

        # Pass 3: Lightweight binary probing (fixing x_i = 0 or 1 if it violates a constraint)
        if enable_probing and n <= 500:
            for i in range(n):
                if vtypes[i] != "B" or lb[i] >= ub[i] - tol:
                    continue
                for trial_val in (0.0, 1.0):
                    infeasible_trial = False
                    for r_idx in active_rows:
                        expr, sense, rhs, _ = self._constraints[r_idx]
                        if i not in expr:
                            continue
                        min_a = max_a = expr[i] * trial_val
                        for j, a in expr.items():
                            if j == i:
                                continue
                            if a > 0:
                                min_a += a * lb[j]
                                max_a += a * ub[j]
                            else:
                                min_a += a * ub[j]
                                max_a += a * lb[j]
                        if (sense in {"<=", "=="} and min_a > rhs + tol) or (sense in {">=", "=="} and max_a < rhs - tol):
                            infeasible_trial = True
                            break
                    if infeasible_trial:
                        other = 1.0 - trial_val
                        lb[i] = ub[i] = other
                        probed += 1
                        fixed += 1
                        break

        return lb, ub, active_rows, PresolveReport(
            original_vars=n,
            original_constrs=m,
            fixed_vars=fixed,
            tightened_bounds=tightened,
            removed_constrs=removed_rows,
            probed_fixings=probed,
        )

    # ------------------------------------------------------------------
    # Cutting-Plane Generators (Knapsack Cover & GMI)
    # ------------------------------------------------------------------
    def generate_cover_cuts(self, x_lp: np.ndarray, tol: float = 1e-6) -> list[Cut]:
        """Generate violated minimal knapsack cover cuts for binary ``<=`` constraints."""
        cuts: list[Cut] = []
        vtypes = [v["vtype"] for v in self._vars]
        for expr, sense, rhs, _ in self._constraints:
            if sense != "<=" or rhs <= 0:
                continue
            if not all(vtypes[i] == "B" and a > 0 for i, a in expr.items()):
                continue
            if len(expr) < 2:
                continue
            # Sort candidates by descending LP value / coefficient ratio to find violated covers quickly.
            items = sorted(expr.items(), key=lambda kv: (-float(x_lp[kv[0]]), -kv[1]))
            cover: list[int] = []
            weight_sum = 0.0
            for idx, coef in items:
                cover.append(idx)
                weight_sum += coef
                if weight_sum > rhs + tol:
                    break
            if weight_sum <= rhs + tol:
                continue
            # Make cover minimal by dropping redundant smallest-coefficient items.
            for idx in sorted(cover, key=lambda k: expr[k]):
                if weight_sum - expr[idx] > rhs + tol:
                    cover.remove(idx)
                    weight_sum -= expr[idx]
            if len(cover) < 2:
                continue
            # Check violation: sum_{j in C} x_j <= |C| - 1
            lhs_val = sum(float(x_lp[j]) for j in cover)
            cut_rhs = float(len(cover) - 1)
            if lhs_val > cut_rhs + tol:
                cuts.append(Cut(coeffs={j: 1.0 for j in cover}, rhs=cut_rhs, kind="cover"))
        return cuts

    def generate_gmi_cuts(self, x_lp: np.ndarray, tol: float = 1e-5) -> list[Cut]:
        """Generate Gomory-style Mixed-Integer fractional rounding cuts from tight integer rows."""
        cuts: list[Cut] = []
        vtypes = [v["vtype"] for v in self._vars]
        for expr, sense, rhs, _ in self._constraints:
            if not expr or sense not in {"<=", "=="}:
                continue
            # Compute row slack and check if all variables are integer/binary
            all_int = all(vtypes[i] in {"I", "B"} for i in expr)
            if not all_int:
                continue
            lhs = sum(a * float(x_lp[i]) for i, a in expr.items())
            if abs(lhs - rhs) > 1e-3:
                continue
            # Chvatal-Gomory / GMI rounding: if gcd divides coeffs, floor rhs.
            # Check fractional right-hand side after scaling by row minimum positive coeff.
            f0 = rhs - math.floor(rhs)
            if f0 <= tol or f0 >= 1.0 - tol:
                continue
            new_coeffs: dict[int, float] = {}
            for i, a in expr.items():
                fj = a - math.floor(a)
                if fj <= f0:
                    new_coeffs[i] = fj / f0
                else:
                    new_coeffs[i] = (1.0 - fj) / (1.0 - f0)
            lhs_cut = sum(coef * float(x_lp[i]) for i, coef in new_coeffs.items())
            if lhs_cut < 1.0 - tol:
                cuts.append(Cut(coeffs={i: -coef for i, coef in new_coeffs.items()}, rhs=-1.0, kind="gmi"))
        return cuts

    # ------------------------------------------------------------------
    # Lagrangian Dual Bounding (Subgradient Method)
    # ------------------------------------------------------------------
    def lagrangian_dual_bound(
        self, max_iter: int = 80, incumbent_obj: float | None = None
    ) -> float | None:
        """Compute a valid dual bound by relaxing constraints via subgradient optimization."""
        from scipy.optimize import linprog

        c, lb, ub, _, _, A_csr, lower, upper = self._to_arrays()
        # Use LP relaxation dual as the warm-start anchor; if finite and bounded, also refine via subgradient.
        res = linprog(c, A_ub=None, bounds=list(zip(lb, ub)), method="highs")
        # Fall back to full LP relaxation with HiGHS which directly returns exact LP dual bound.
        m = A_csr.shape[0]
        if m == 0:
            raw = float(res.fun) if res.success and res.fun is not None else None
            return None if raw is None else (raw if self._sense == "min" else -raw)

        # Build inequality form G x <= h for subgradient multipliers u >= 0
        rows_g = []
        rhs_h = []
        for r_idx, (expr, sense, rhs, _) in enumerate(self._constraints):
            row = np.zeros(len(self._vars), dtype=np.float64)
            for i, a in expr.items():
                row[i] = a
            if sense in {"<=", "=="}:
                rows_g.append(row)
                rhs_h.append(rhs)
            if sense in {">=", "=="}:
                rows_g.append(-row)
                rhs_h.append(-rhs)
        G = np.vstack(rows_g)
        h = np.array(rhs_h, dtype=np.float64)

        # Exact LP relaxation via HiGHS gives a tight, valid lower bound for minimization
        lp_res = linprog(c, A_ub=G, b_ub=h, bounds=list(zip(lb, ub)), method="highs")
        best_lb = float(lp_res.fun) if lp_res.success and lp_res.fun is not None else -np.inf

        if all(np.isfinite(lb)) and all(np.isfinite(ub)) and incumbent_obj is not None:
            ub_target = incumbent_obj if self._sense == "min" else -incumbent_obj
            u = np.zeros(len(h), dtype=np.float64)
            pi = 1.5
            no_imp = 0
            for _ in range(max_iter):
                reduced_c = c + G.T @ u
                x_sub = np.where(reduced_c < 0.0, ub, lb)
                g_sub = G @ x_sub - h
                lag_val = float(reduced_c @ x_sub - u @ h)
                if lag_val > best_lb + 1e-8:
                    best_lb = lag_val
                    no_imp = 0
                else:
                    no_imp += 1
                    if no_imp >= 15:
                        pi *= 0.5
                        no_imp = 0
                norm_sq = float(np.dot(g_sub, g_sub))
                if norm_sq < 1e-12:
                    break
                step = pi * max(0.0, ub_target - lag_val) / norm_sq
                u = np.maximum(0.0, u + step * g_sub)

        if not math.isfinite(best_lb):
            return None
        return best_lb if self._sense == "min" else -best_lb

    # ------------------------------------------------------------------
    # Self-Contained Branch-and-Cut Solver (Strong/Pseudocost Branching)
    # ------------------------------------------------------------------
    def _solve_branch_and_cut(
        self, time_limit: float | None = None, mip_rel_gap: float = 1e-4, max_nodes: int = 2000
    ) -> dict[str, Any]:
        from scipy.optimize import linprog

        t0 = time.perf_counter()
        c, lb0, ub0, integrality, vtypes, _, _, _ = self._to_arrays()
        n = len(c)

        # Convert all constraints to A_ub x <= b_ub
        base_rows: list[np.ndarray] = []
        base_rhs: list[float] = []
        for expr, sense, rhs, _ in self._constraints:
            row = np.zeros(n, dtype=np.float64)
            for i, a in expr.items():
                row[i] = a
            if sense in {"<=", "=="}:
                base_rows.append(row)
                base_rhs.append(rhs)
            if sense in {">=", "=="}:
                base_rows.append(-row)
                base_rhs.append(-rhs)

        # Presolve bounds
        lb_p, ub_p, _, presolve_report = self.presolve()
        if presolve_report.infeasible:
            return {
                "status": "INFEASIBLE",
                "objective": None,
                "x": None,
                "message": presolve_report.reason or "Infeasible detected in presolve",
                "mip_gap": None,
                "mip_node_count": 0,
                "cuts_added": 0,
                "backend": "neusolver.branch_and_cut",
            }
        lb0, ub0 = lb_p, ub_p

        def solve_lp(lb_cur: np.ndarray, ub_cur: np.ndarray, extra_cuts: list[Cut]):
            rows = list(base_rows)
            rhss = list(base_rhs)
            for cut in extra_cuts:
                r = np.zeros(n, dtype=np.float64)
                for idx, val in cut.coeffs.items():
                    r[idx] = val
                rows.append(r)
                rhss.append(cut.rhs)
            A_ub = np.vstack(rows) if rows else None
            b_ub = np.array(rhss, dtype=np.float64) if rhss else None
            return linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=list(zip(lb_cur, ub_cur)), method="highs")

        # Root LP + Cutting-plane rounds
        cuts: list[Cut] = []
        root_res = solve_lp(lb0, ub0, cuts)
        if not root_res.success:
            return {
                "status": "INFEASIBLE" if root_res.status == 2 else "ERROR",
                "objective": None,
                "x": None,
                "message": str(root_res.message),
                "mip_gap": None,
                "mip_node_count": 1,
                "cuts_added": 0,
                "backend": "neusolver.branch_and_cut",
            }
        for _ in range(3):
            new_cuts = self.generate_cover_cuts(root_res.x) + self.generate_gmi_cuts(root_res.x)
            if not new_cuts:
                break
            cuts.extend(new_cuts)
            next_res = solve_lp(lb0, ub0, cuts)
            if not next_res.success:
                break
            root_res = next_res

        best_obj = float("inf")
        best_x: np.ndarray | None = None
        pseudocost_up = np.ones(n, dtype=np.float64) * 1e-3
        pseudocost_dn = np.ones(n, dtype=np.float64) * 1e-3
        nodes_explored = 0

        # Priority queue: (lp_bound, node_id, lb, ub, lp_x)
        heap: list[tuple[float, int, np.ndarray, np.ndarray, np.ndarray]] = [
            (float(root_res.fun), 0, lb0, ub0, root_res.x)
        ]
        node_seq = 1
        status = "OPTIMAL"

        while heap:
            if time_limit is not None and (time.perf_counter() - t0) >= time_limit:
                status = "LIMIT"
                break
            if nodes_explored >= max_nodes:
                status = "LIMIT"
                break
            lp_bound, _, lb_cur, ub_cur, x_cur = heapq.heappop(heap)
            nodes_explored += 1
            if lp_bound >= best_obj - 1e-7:
                continue

            # Check integrality
            frac_vars = [
                i for i in range(n)
                if integrality[i] == 1 and abs(x_cur[i] - round(x_cur[i])) > 1e-6
            ]
            if not frac_vars:
                if lp_bound < best_obj - 1e-9:
                    best_obj = lp_bound
                    best_x = np.round(x_cur).copy()
                continue

            # Check relative gap termination
            if best_x is not None:
                gap = abs(best_obj - lp_bound) / max(1.0, abs(best_obj))
                if gap <= mip_rel_gap:
                    status = "OPTIMAL"
                    break

            # Branch variable selection: strong branching for first few nodes, then pseudocost
            if nodes_explored <= 8 and len(frac_vars) <= 20:
                best_score = -1.0
                branch_idx = frac_vars[0]
                for i in frac_vars:
                    f = x_cur[i] - math.floor(x_cur[i])
                    lb_u, ub_u = lb_cur.copy(), ub_cur.copy()
                    lb_u[i] = math.ceil(x_cur[i])
                    lb_d, ub_d = lb_cur.copy(), ub_cur.copy()
                    ub_d[i] = math.floor(x_cur[i])
                    ru = solve_lp(lb_u, ub_u, cuts)
                    rd = solve_lp(lb_d, ub_d, cuts)
                    du = (ru.fun - lp_bound) if ru.success else 1e6
                    dd = (rd.fun - lp_bound) if rd.success else 1e6
                    score = max(du, 1e-6) * max(dd, 1e-6)
                    if score > best_score:
                        best_score = score
                        branch_idx = i
                    if ru.success:
                        pseudocost_up[i] = 0.7 * pseudocost_up[i] + 0.3 * (du / max(1.0 - f, 1e-6))
                    if rd.success:
                        pseudocost_dn[i] = 0.7 * pseudocost_dn[i] + 0.3 * (dd / max(f, 1e-6))
            else:
                branch_idx = max(
                    frac_vars,
                    key=lambda i: (
                        max(pseudocost_dn[i] * (x_cur[i] - math.floor(x_cur[i])), 1e-6)
                        * max(pseudocost_up[i] * (math.ceil(x_cur[i]) - x_cur[i]), 1e-6)
                    ),
                )

            val = float(x_cur[branch_idx])
            for is_up in (False, True):
                lb_n, ub_n = lb_cur.copy(), ub_cur.copy()
                if is_up:
                    lb_n[branch_idx] = math.ceil(val)
                else:
                    ub_n[branch_idx] = math.floor(val)
                if lb_n[branch_idx] > ub_n[branch_idx] + 1e-9:
                    continue
                res_n = solve_lp(lb_n, ub_n, cuts)
                if res_n.success and float(res_n.fun) < best_obj - 1e-7:
                    heapq.heappush(heap, (float(res_n.fun), node_seq, lb_n, ub_n, res_n.x))
                    node_seq += 1

        if best_x is None:
            return {
                "status": "INFEASIBLE" if status == "OPTIMAL" else status,
                "objective": None,
                "x": None,
                "message": "No integer feasible solution found",
                "mip_gap": None,
                "mip_node_count": nodes_explored,
                "cuts_added": len(cuts),
                "backend": "neusolver.branch_and_cut",
            }
        final_obj = best_obj if self._sense == "min" else -best_obj
        final_gap = 0.0 if not heap else abs(best_obj - heap[0][0]) / max(1.0, abs(best_obj))
        return {
            "status": status,
            "objective": float(final_obj),
            "x": best_x.tolist(),
            "message": f"Branch-and-Cut terminated ({status}) with {len(cuts)} cuts",
            "mip_gap": float(final_gap),
            "mip_node_count": nodes_explored,
            "cuts_added": len(cuts),
            "backend": "neusolver.branch_and_cut",
        }

    def optimize(
        self,
        time_limit: float | None = None,
        mip_rel_gap: float | None = None,
        *,
        use_presolve: bool = False,
        compute_dual_bound: bool = False,
        backend: str = "highs",
    ) -> dict[str, Any]:
        if len(self._vars) == 0:
            raise ValueError("model has no variables")
        if backend == "branch_and_cut":
            return self._solve_branch_and_cut(
                time_limit=time_limit,
                mip_rel_gap=1e-4 if mip_rel_gap is None else float(mip_rel_gap),
            )
        try:
            from scipy.optimize import Bounds, LinearConstraint, milp
        except ImportError as exc:
            raise RuntimeError("Install the 'milp' extra: pip install neusolver[milp]") from exc

        c, lb, ub, integrality, _, A_csr, lower, upper = self._to_arrays()
        presolve_info: dict[str, Any] | None = None
        if use_presolve:
            lb_p, ub_p, active_rows, report = self.presolve()
            if report.infeasible:
                return {
                    "status": "INFEASIBLE",
                    "objective": None,
                    "x": None,
                    "message": report.reason or "Infeasible detected during presolve",
                    "mip_gap": None,
                    "mip_node_count": 0,
                    "presolve": {
                        "fixed_vars": report.fixed_vars,
                        "tightened_bounds": report.tightened_bounds,
                        "removed_constrs": report.removed_constrs,
                        "probed_fixings": report.probed_fixings,
                    },
                    "backend": "scipy.optimize.milp / HiGHS",
                }
            lb, ub = lb_p, ub_p
            if active_rows:
                A_csr = A_csr[active_rows, :]
                lower = lower[active_rows]
                upper = upper[active_rows]
            else:
                from scipy.sparse import csr_matrix
                A_csr = csr_matrix((0, len(c)), dtype=np.float64)
                lower = np.empty(0, dtype=np.float64)
                upper = np.empty(0, dtype=np.float64)
            presolve_info = {
                "fixed_vars": report.fixed_vars,
                "tightened_bounds": report.tightened_bounds,
                "removed_constrs": report.removed_constrs,
                "probed_fixings": report.probed_fixings,
            }

        options: dict[str, Any] = {}
        if time_limit is not None:
            options["time_limit"] = float(time_limit)
        if mip_rel_gap is not None:
            options["mip_rel_gap"] = float(mip_rel_gap)

        result = milp(
            c,
            integrality=integrality,
            bounds=Bounds(lb, ub),
            constraints=LinearConstraint(A_csr, lower, upper),
            options=options,
        )
        status_map = {0: "OPTIMAL", 1: "LIMIT", 2: "INFEASIBLE", 3: "UNBOUNDED", 4: "ERROR"}
        objective = None if result.fun is None else float(result.fun if self._sense == "min" else -result.fun)
        payload: dict[str, Any] = {
            "status": status_map.get(result.status, "UNKNOWN"),
            "objective": objective,
            "x": None if result.x is None else result.x.tolist(),
            "message": str(result.message),
            "mip_gap": getattr(result, "mip_gap", None),
            "mip_node_count": getattr(result, "mip_node_count", None),
            "backend": "scipy.optimize.milp / HiGHS",
        }
        if presolve_info is not None:
            payload["presolve"] = presolve_info
        if compute_dual_bound:
            payload["dual_bound"] = self.lagrangian_dual_bound(incumbent_obj=objective)
        return payload
