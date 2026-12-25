from __future__ import annotations

from dataclasses import dataclass, field
from math import inf
from typing import Any


# Default CC-CV fast-charging piecewise-linear concave multipliers:
# (soc_fraction, relative_charging_power_multiplier).
# Full power (1.0x) up to 80% SoC (Constant Current), tapering cleanly above 80% (Constant Voltage).
DEFAULT_CC_CV_CURVE: tuple[tuple[float, float], ...] = (
    (0.0, 1.0),
    (0.80, 1.0),
    (0.90, 0.55),
    (0.95, 0.35),
    (1.00, 0.20),
)


def validate_charging_curve(curve: tuple[tuple[float, float], ...]) -> None:
    if len(curve) < 2:
        raise ValueError("charging_curve must contain at least 2 breakpoints")
    if abs(curve[0][0] - 0.0) > 1e-9 or abs(curve[-1][0] - 1.0) > 1e-9:
        raise ValueError("charging_curve must start at soc=0.0 and end at soc=1.0")
    prev_soc = -1.0
    for soc, mult in curve:
        if soc <= prev_soc or soc < 0.0 or soc > 1.0:
            raise ValueError("charging_curve soc breakpoints must be strictly increasing in [0, 1]")
        if mult <= 0.0:
            raise ValueError("charging_curve power multipliers must be > 0")
        prev_soc = soc


def cc_cv_charging_minutes(
    start_kwh: float,
    target_kwh: float,
    battery_kwh: float,
    station_power_kw: float,
    curve: tuple[tuple[float, float], ...] | None = None,
) -> float:
    """Compute exact charging duration (minutes) under linear or piecewise-linear CC-CV physics.

    When ``curve`` is ``None``, reduces to linear charging:
    ``((target_kwh - start_kwh) / station_power_kw) * 60.0``.
    When ``curve`` is provided, integrates ``dt = dE / (P_max * mult(soc))`` across each
    breakpoint segment using the segment's average effective power multiplier.
    """
    if target_kwh <= start_kwh + 1e-12:
        return 0.0
    if station_power_kw <= 0.0 or battery_kwh <= 0.0:
        raise ValueError("station_power_kw and battery_kwh must be positive")
    if curve is None:
        return ((target_kwh - start_kwh) / station_power_kw) * 60.0

    soc_start = max(0.0, min(1.0, start_kwh / battery_kwh))
    soc_end = max(0.0, min(1.0, target_kwh / battery_kwh))
    total_minutes = 0.0

    for idx in range(len(curve) - 1):
        s0, m0 = curve[idx]
        s1, m1 = curve[idx + 1]
        lo = max(soc_start, s0)
        hi = min(soc_end, s1)
        if hi <= lo + 1e-12:
            continue
        seg_energy = (hi - lo) * battery_kwh
        # Interpolate multiplier at lo and hi for smooth concave taper.
        span = s1 - s0
        t_lo = (lo - s0) / span
        t_hi = (hi - s0) / span
        eff_lo = m0 + (m1 - m0) * t_lo
        eff_hi = m0 + (m1 - m0) * t_hi
        avg_mult = 0.5 * (eff_lo + eff_hi)
        eff_power_kw = station_power_kw * max(avg_mult, 1e-6)
        total_minutes += (seg_energy / eff_power_kw) * 60.0

    return total_minutes


@dataclass(frozen=True, slots=True)
class Node:
    """A depot, customer, or charging station.

    Coordinates are planar kilometres in a local projection (not latitude/longitude).
    Time fields are minutes from the planning horizon's start.
    """

    id: str
    x: float
    y: float
    kind: str = "customer"  # depot | customer | station
    demand: float = 0.0
    ready_time: float = 0.0
    due_time: float = inf
    service_minutes: float = 0.0
    charging_power_kw: float | None = None
    elevation_m: float = 0.0

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Node id must not be empty")
        if self.kind not in {"depot", "customer", "station"}:
            raise ValueError(f"Unsupported node kind: {self.kind}")
        if self.demand < 0 or self.service_minutes < 0:
            raise ValueError("Demand and service time must be non-negative")
        if self.ready_time < 0 or self.due_time < self.ready_time:
            raise ValueError("Invalid time window")
        if self.kind == "station" and (self.charging_power_kw is None or self.charging_power_kw <= 0):
            raise ValueError("A charging station needs charging_power_kw > 0")


@dataclass(frozen=True, slots=True)
class Vehicle:
    id: str
    capacity: float
    battery_kwh: float
    initial_charge_kwh: float
    reserve_kwh: float
    consumption_kwh_per_km: float
    speed_kmph: float = 40.0
    max_route_minutes: float = inf
    fixed_cost_km: float = 0.0
    curb_weight_kg: float = 2000.0
    load_weight_kg_per_unit: float = 25.0
    energy_load_factor: float = 0.0
    charging_curve: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("Vehicle id must not be empty")
        if self.capacity <= 0 or self.battery_kwh <= 0:
            raise ValueError("Vehicle capacity and battery capacity must be positive")
        if not (0 <= self.reserve_kwh < self.battery_kwh):
            raise ValueError("Reserve must be non-negative and smaller than battery capacity")
        if not (self.reserve_kwh <= self.initial_charge_kwh <= self.battery_kwh):
            raise ValueError("Initial charge must be between reserve and battery capacity")
        if self.consumption_kwh_per_km <= 0 or self.speed_kmph <= 0:
            raise ValueError("Consumption and speed must be positive")
        if self.max_route_minutes <= 0 or self.fixed_cost_km < 0:
            raise ValueError("Invalid route limit or fixed cost")
        if self.energy_load_factor < 0:
            raise ValueError("energy_load_factor must be non-negative")
        if self.curb_weight_kg <= 0 or self.load_weight_kg_per_unit < 0:
            raise ValueError("Invalid vehicle weight parameters")
        if self.charging_curve is not None:
            validate_charging_curve(self.charging_curve)


@dataclass(frozen=True, slots=True)
class Problem:
    depot: Node
    customers: tuple[Node, ...]
    vehicles: tuple[Vehicle, ...]
    stations: tuple[Node, ...] = ()
    road_factor: float = 1.15

    def __post_init__(self) -> None:
        if self.depot.kind != "depot":
            raise ValueError("depot must have kind='depot'")
        if not self.vehicles:
            raise ValueError("At least one vehicle is required")
        if self.road_factor < 1:
            raise ValueError("road_factor must be >= 1.0")
        if any(node.kind != "customer" for node in self.customers):
            raise ValueError("All customers must have kind='customer'")
        if any(node.kind != "station" for node in self.stations):
            raise ValueError("All stations must have kind='station'")
        ids = [self.depot.id] + [n.id for n in self.customers] + [n.id for n in self.stations]
        if len(ids) != len(set(ids)):
            raise ValueError("Node IDs must be globally unique")
        vehicle_ids = [v.id for v in self.vehicles]
        if len(vehicle_ids) != len(set(vehicle_ids)):
            raise ValueError("Vehicle IDs must be unique")
        for customer in self.customers:
            if customer.demand <= 0:
                raise ValueError(f"Customer {customer.id} must have positive demand")

    @property
    def customer_by_id(self) -> dict[str, Node]:
        return {node.id: node for node in self.customers}


@dataclass(slots=True)
class StopEvent:
    node_id: str
    kind: str
    arrival_min: float
    departure_min: float
    battery_arrival_kwh: float
    battery_departure_kwh: float
    load_after: float


@dataclass(slots=True)
class RouteMetrics:
    vehicle_id: str
    customer_order: list[str]
    distance_km: float
    drive_minutes: float
    charging_minutes: float
    waiting_minutes: float
    service_minutes: float
    finish_minutes: float
    energy_used_kwh: float
    load: float
    events: list[StopEvent] = field(default_factory=list)


@dataclass(slots=True)
class SolveResult:
    status: str
    objective_km_equivalent: float
    total_distance_km: float
    vehicles_used: int
    routes: dict[str, RouteMetrics]
    unassigned_customers: list[str]
    iterations: int
    runtime_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def event_dict(event: StopEvent) -> dict[str, Any]:
            return {
                "node_id": event.node_id,
                "kind": event.kind,
                "arrival_min": round(event.arrival_min, 3),
                "departure_min": round(event.departure_min, 3),
                "battery_arrival_kwh": round(event.battery_arrival_kwh, 3),
                "battery_departure_kwh": round(event.battery_departure_kwh, 3),
                "load_after": round(event.load_after, 3),
            }

        route_data: dict[str, Any] = {}
        for vehicle_id, route in self.routes.items():
            route_data[vehicle_id] = {
                "customer_order": route.customer_order,
                "distance_km": round(route.distance_km, 3),
                "drive_minutes": round(route.drive_minutes, 3),
                "charging_minutes": round(route.charging_minutes, 3),
                "waiting_minutes": round(route.waiting_minutes, 3),
                "service_minutes": round(route.service_minutes, 3),
                "finish_minutes": round(route.finish_minutes, 3),
                "energy_used_kwh": round(route.energy_used_kwh, 3),
                "load": round(route.load, 3),
                "events": [event_dict(event) for event in route.events],
            }
        return {
            "status": self.status,
            "objective_km_equivalent": round(self.objective_km_equivalent, 3),
            "total_distance_km": round(self.total_distance_km, 3),
            "vehicles_used": self.vehicles_used,
            "routes": route_data,
            "unassigned_customers": self.unassigned_customers,
            "iterations": self.iterations,
            "runtime_seconds": round(self.runtime_seconds, 4),
            "metadata": self.metadata,
        }
