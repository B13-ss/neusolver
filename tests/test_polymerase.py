import numpy as np

from neusolver.core.polymerase import (
    CodonEncoder,
    LogSemiringMatrix,
    ParallelPolymeraseSwarm,
    PolymeraseTransducer,
)
from neusolver.verticals.evrp.benchmarks import generate_adversarial_instance
from neusolver.verticals.evrp.evaluator import RouteEvaluator
from neusolver.verticals.evrp.solver import EVRPTWSolver, SolverConfig


def test_codon_bit_packing_lossless_round_trip():
    enc = CodonEncoder(max_slack=1440.0, max_energy=200.0)
    boundary_cases = [
        (0, 0, 0, 0, 0),
        (65535, 255, 65535, 65535, 255),
        (12345, CodonEncoder.NODE_FAST_CHARGER, 32768, 1024, 42),
        (1, CodonEncoder.NODE_CUSTOMER, 1, 65534, 200),
    ]
    for nid, ntype, sl_q, en_q, aff in boundary_cases:
        codon = enc.encode_codon(nid, ntype, sl_q, en_q, aff, already_quantized=True)
        decoded = enc.decode_codon(codon, dequantize=False)
        assert decoded["node_id"] == nid
        assert decoded["node_type"] == ntype
        assert decoded["tw_slack_q"] == sl_q
        assert decoded["energy_or_soc_q"] == en_q
        assert decoded["affinity_tier"] == aff

    # Vectorized round-trip
    nids = np.array([c[0] for c in boundary_cases], dtype=np.int32)
    ntypes = np.array([c[1] for c in boundary_cases], dtype=np.int32)
    slacks = np.array([c[2] for c in boundary_cases], dtype=np.int32)
    energies = np.array([c[3] for c in boundary_cases], dtype=np.int32)
    affs = np.array([c[4] for c in boundary_cases], dtype=np.int32)
    packed = enc.encode_sequence(nids, ntypes, slacks, energies, affs, already_quantized=True)
    assert packed.dtype == np.uint64
    unpacked = enc.decode_sequence(packed)
    assert np.array_equal(unpacked["node_id"], nids)
    assert np.array_equal(unpacked["node_type"], ntypes)
    assert np.array_equal(unpacked["tw_slack_q"], slacks)
    assert np.array_equal(unpacked["energy_or_soc_q"], energies)
    assert np.array_equal(unpacked["affinity_tier"], affs)


def test_log_semiring_numerical_stability():
    extremes = np.array([-1e6, -500.0, 0.0, 500.0, 1e6], dtype=np.float64)
    lse = LogSemiringMatrix.logsumexp(extremes)
    assert np.isfinite(lse)
    assert abs(lse - 1e6) < 1e-6

    dist = np.array([[0.0, 10.0, 50.0], [10.0, 0.0, 15.0], [50.0, 15.0, 0.0]])
    energy = dist * 0.5
    sr = LogSemiringMatrix(dist, energy)
    probs = sr.boltzmann_distribution(sr.log_affinity[0, 1:], temperature=1.0)
    assert np.isfinite(probs).all()
    assert abs(float(np.sum(probs)) - 1.0) < 1e-9
    assert probs[0] > probs[1]  # closer node has higher Boltzmann probability


def test_proofreading_prunes_immediately_and_inserts_charger_when_reachable():
    # Node 0 = depot, Node 1 = customer (far), Node 2 = station (midpoint), Node 3 = unreachable far customer
    dist = np.array([
        [0.0, 14.0, 7.0, 40.0],
        [14.0, 0.0, 7.0, 30.0],
        [7.0, 7.0, 0.0, 35.0],
        [40.0, 30.0, 35.0, 0.0],
    ])
    energy = dist.copy()  # 1 kWh per km
    sr = LogSemiringMatrix(dist, energy)

    # Case A: No charger excision -> pruned immediately at step 0 (0 -> 1 needs 14 > 10)
    td_no_chg = PolymeraseTransducer(sr, depot_idx=0, station_indices=(2,), max_battery=10.0, reserve_battery=0.0)
    res_pruned = td_no_chg.transcribe_route([0, 1, 3], allow_charger_excision=False)
    assert not res_pruned.valid
    assert res_pruned.pruned_at_step == 0
    assert res_pruned.reason == "battery_depleted"

    # Case B: With charger excision -> inserts station 2 between 0 and 1!
    res_repaired = td_no_chg.transcribe_route([0, 1], allow_charger_excision=True, encode_codons=True)
    assert res_repaired.valid
    assert res_repaired.charger_insertions == 1
    assert res_repaired.route == [0, 2, 1]
    assert res_repaired.codons is not None and res_repaired.codons.dtype == np.uint64


def test_evrp_solver_polymerase_integration_and_crossover():
    prob = generate_adversarial_instance(
        n_customers=20, n_stations=4, seed=21, thin_tw=False,
        nonlinear_charging=True, load_dependent_energy=False,
    )
    solver = EVRPTWSolver(
        prob,
        SolverConfig(iterations=20, seed=17, use_polymerase_engine=True, polymerase_swarm_size=256),
    )
    res = solver.solve()
    assert res.status == "FEASIBLE"
    assert res.metadata["polymerase_engine"] is True
    assert res.metadata["polymerase_strands_per_sec"] > 0.0
    assert res.metadata["polymerase_elite_pool_added"] >= 0

    route_a = [c.id for c in prob.customers[:5]]
    route_b = [c.id for c in prob.customers[5:10]]
    child = solver.polymerase_splice_recombine(route_a, route_b)
    assert len(child) == len(set(child))
    assert set(child).issubset(set(route_a) | set(route_b))


def test_polymerase_swarm_throughput_200_and_500_nodes():
    for n_cust, swarm_n in ((200, 512), (500, 256)):
        prob = generate_adversarial_instance(
            n_customers=n_cust, n_stations=10, seed=n_cust, thin_tw=False,
            nonlinear_charging=False, load_dependent_energy=False,
        )
        ev = RouteEvaluator(prob)
        v0 = prob.vehicles[0]
        dist_mat = ev.dist_matrix
        energy_mat = dist_mat * v0.consumption_kwh_per_km
        sr = LogSemiringMatrix(dist_mat, energy_mat)
        td = PolymeraseTransducer(
            sr,
            depot_idx=ev.depot_idx,
            station_indices=ev.station_indices,
            demands=ev.demand_arr,
            ready_times=ev.ready_arr,
            due_times=ev.due_arr,
            service_times=ev.service_arr,
            capacity=v0.capacity,
            max_battery=v0.battery_kwh,
            initial_battery=v0.initial_charge_kwh,
            reserve_battery=v0.reserve_kwh,
            speed_kmpm=v0.speed_kmph / 60.0,
            max_route_minutes=v0.max_route_minutes,
            charge_rates_kwh_per_min=ev.charge_kw_arr / 60.0,
        )
        swarm = ParallelPolymeraseSwarm(td, seed=42)
        stats = swarm.run(ev.customer_indices, swarm_size=swarm_n, max_strand_len=16, top_elite=16)
        assert stats.strands_attempted == swarm_n
        assert stats.strands_per_second > 100.0
        assert stats.strands_feasible > 0
