import numpy as np

from neusolver.core.model import Model


def test_presolve_reduces_redundant_rows_and_tightens_bounds():
    m = Model("presolve_test")
    x = m.addVars(3, lb=0, ub=10, vtype="I")
    m.addConstr({x[0]: 1}, "<=", 4)  # singleton row tightening x0 <= 4
    m.addConstr({x[1]: 1}, ">=", 2)  # singleton row tightening x1 >= 2
    m.addConstr({x[0]: 1, x[1]: 1}, "<=", 100)  # redundant
    m.setObjective({x[0]: 1, x[1]: 2, x[2]: 3}, "min")
    lb, ub, active_rows, report = m.presolve()
    assert not report.infeasible
    assert ub[0] <= 4.0 + 1e-9
    assert lb[1] >= 2.0 - 1e-9
    assert report.removed_constrs >= 2
    assert report.fixed_vars >= 1  # x2 dual-fixed to lb=0


def test_branch_and_cut_matches_highs_on_knapsack():
    m = Model("knapsack_bc")
    x = m.addVars(5, lb=0, ub=1, vtype="B")
    weights = [12, 7, 11, 8, 9]
    values = [24, 13, 23, 15, 16]
    m.addConstr({x[i]: weights[i] for i in range(5)}, "<=", 26)
    m.setObjective({x[i]: values[i] for i in range(5)}, "max")

    res_highs = m.optimize(backend="highs", use_presolve=True, compute_dual_bound=True)
    res_bc = m.optimize(backend="branch_and_cut")
    assert res_highs["status"] == "OPTIMAL"
    assert res_bc["status"] == "OPTIMAL"
    assert abs(res_highs["objective"] - res_bc["objective"]) < 1e-6
    assert res_highs["dual_bound"] is not None
    assert res_highs["dual_bound"] >= res_highs["objective"] - 1e-6


def test_cover_cut_generator_finds_violated_minimal_cover():
    m = Model("cover_test")
    x = m.addVars(3, lb=0, ub=1, vtype="B")
    m.addConstr({x[0]: 2, x[1]: 2, x[2]: 2}, "<=", 3)
    cuts = m.generate_cover_cuts(np.array([0.8, 0.8, 0.2]))
    assert len(cuts) == 1
    assert cuts[0].kind == "cover"
    assert abs(cuts[0].rhs - 1.0) < 1e-9
