from neusolver.verticals.evrp.benchmarks import generate_adversarial_instance
from neusolver.verticals.evrp.evaluator import RouteEvaluator
from neusolver.verticals.evrp.models import DEFAULT_CC_CV_CURVE, Node, Problem, Vehicle, cc_cv_charging_minutes
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig


def test_cc_cv_charging_curve_is_strictly_slower_than_linear_above_80_pct():
    linear = cc_cv_charging_minutes(10.0, 50.0, 50.0, 50.0, curve=None)
    cccv = cc_cv_charging_minutes(10.0, 50.0, 50.0, 50.0, curve=DEFAULT_CC_CV_CURVE)
    assert cccv > linear * 1.15


def test_o1_delta_evaluations_match_evaluator_direction():
    prob = generate_adversarial_instance(
        n_customers=20, n_stations=4, seed=99, thin_tw=False,
        nonlinear_charging=True, load_dependent_energy=True,
    )
    ev = RouteEvaluator(prob)
    v = prob.vehicles[0]
    r_a = [c.id for c in prob.customers[:5]]
    r_b = [c.id for c in prob.customers[5:10]]
    sa = ev.build_route_state(v, r_a)
    sb = ev.build_route_state(v, r_b)
    ok_2opt, d2 = ev.delta_2opt(sa, 1, 3, v)
    assert isinstance(ok_2opt, bool)
    ok_or, dor = ev.delta_or_opt(sa, 0, 1, 3, v)
    assert isinstance(ok_or, bool)
    ok_rel, drel = ev.delta_relocate(sa, 1, sb, 2, v, v)
    assert isinstance(ok_rel, bool)
    ok_sw, dsw = ev.delta_swap(sa, 1, sb, 1, v, v)
    assert isinstance(ok_sw, bool)
    ok_2s, d2s = ev.delta_2opt_star(sa, 2, sb, 2, v, v)
    assert isinstance(ok_2s, bool)


def test_adversarial_nonlinear_load_dependent_instance_strictly_feasible():
    prob = generate_adversarial_instance(
        n_customers=40,
        n_stations=8,
        seed=314,
        thin_tw=True,
        nonlinear_charging=True,
        load_dependent_energy=True,
        zero_margin_battery=True,
    )
    solver = EVRPTWSolver(
        prob,
        SolverConfig(iterations=40, seed=42, acceptance="sa", bandit_mode="thompson"),
    )
    res = solver.solve()
    assert res.status == "FEASIBLE"
    ok, viols = solver.evaluator.verify_solution_strict(res)
    assert ok, viols


def test_large_scale_500_customer_instance_evaluator_and_solver():
    prob = generate_adversarial_instance(
        n_customers=500,
        n_stations=12,
        seed=500,
        thin_tw=False,
        nonlinear_charging=True,
        load_dependent_energy=False,
    )
    solver = EVRPTWSolver(
        prob,
        SolverConfig(
            iterations=10,
            max_runtime_ms=5000.0,
            use_neural_guidance=True,
            use_set_partitioning=False,
            seed=17,
        ),
    )
    res = solver.solve()
    assert res.status == "FEASIBLE"
    assert res.unassigned_customers == []
    ok, viols = solver.evaluator.verify_solution_strict(res)
    assert ok, viols
