from neusolver.core.model import Model


def test_binary_milp_solves_knapsack():
    model = Model("tiny-knapsack")
    x = model.addVars(2, lb=0, ub=1, vtype="B")
    model.addConstr({x[0]: 2, x[1]: 1}, "<=", 2)
    model.setObjective({x[0]: 3, x[1]: 2}, "max")
    result = model.optimize()
    assert result["status"] == "OPTIMAL"
    assert abs(result["objective"] - 3.0) < 1e-7
    assert result["x"] == [1.0, 0.0]
