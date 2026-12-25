"""Physics-first terrain engine for NeuSolver EVRPTW."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

G_M_S2 = 9.81
RHO0_KG_M3 = 1.225
T0_KELVIN = 288.15
SCALE_HEIGHT_M = 8434.5
KMH_TO_MPS = 1.0 / 3.6


@dataclass(frozen=True)
class VehiclePhysicsParams:
    cd: float = 0.55
    frontal_area_m2: float = 8.0
    mass_empty_kg: float = 9000.0
    payload_kg: float = 3000.0
    crr0: float = 0.006
    crr1: float = 0.00012
    eta_low: float = 0.72
    eta_nom: float = 0.88
    eta_high: float = 0.80
    eta_regen_max: float = 0.60
    regen_power_kw: float = 120.0
    hvac_base_kw: float = 2.0
    hvac_per_delta_c_kw: float = 0.35
    cabin_temp_c: float = 21.0
    cold_derate_c: float = 5.0
    cold_derate_per_c: float = 0.01
    grip_dry: float = 0.85

    def __post_init__(self) -> None:
        for name in ("cd", "frontal_area_m2", "mass_empty_kg", "payload_kg"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be > 0")
        if not 0.0 < self.crr0 < 0.05:
            raise ValueError(f"crr0 unreasonable: {self.crr0}")
        if not 0.0 < self.eta_nom <= 1.0:
            raise ValueError("eta_nom must be in (0, 1]")
        if not 0.0 <= self.eta_regen_max <= 1.0:
            raise ValueError("eta_regen_max must be in [0, 1]")


def air_density_kg_m3(
    elev_m: np.ndarray | float, temp_c: float = 20.0
) -> np.ndarray:
    elev = np.asarray(elev_m, dtype=np.float64)
    rho_h = RHO0_KG_M3 * np.exp(-elev / SCALE_HEIGHT_M)
    return rho_h * T0_KELVIN / (temp_c + 273.15)


def rolling_resistance_coeff(
    v_kmh: np.ndarray, crr0: float, crr1: float
) -> np.ndarray:
    return np.clip(
        crr0 + crr1 * np.asarray(v_kmh, dtype=np.float64),
        0.0,
        0.05,
    )


def drivetrain_efficiency(
    v_kmh: np.ndarray, params: VehiclePhysicsParams
) -> np.ndarray:
    return np.interp(
        np.asarray(v_kmh, dtype=np.float64),
        np.array([20.0, 70.0, 110.0]),
        np.array([params.eta_low, params.eta_nom, params.eta_high]),
    )


def cornering_speed_cap_kmph(
    curvature_km_inv: np.ndarray,
    grip: float,
    storm_severity: np.ndarray | None = None,
) -> np.ndarray:
    kappa = np.abs(np.asarray(curvature_km_inv, dtype=np.float64))
    mu = np.full_like(kappa, grip)
    if storm_severity is not None:
        mu *= 1.0 - 0.45 * np.clip(storm_severity, 0.0, 1.0)
    kappa_m_inv = np.maximum(kappa / 1000.0, 1e-9)
    cap_mps = np.sqrt(mu * G_M_S2 / kappa_m_inv)
    return np.where(kappa < 1e-9, np.inf, cap_mps / KMH_TO_MPS)


def usable_battery_fraction(
    ambient_temp_c: float, params: VehiclePhysicsParams
) -> float:
    deficit = max(0.0, params.cold_derate_c - ambient_temp_c)
    return float(
        np.clip(
            1.0 - deficit * params.cold_derate_per_c,
            0.5,
            1.0,
        )
    )


@dataclass(frozen=True)
class PhysicsMatrices:
    time_min: np.ndarray
    energy_kwh: np.ndarray
    effective_speed_kmph: np.ndarray
    slope_pct: np.ndarray
    storm_severity: np.ndarray
    blocked_mask: np.ndarray
    traction_force_n: np.ndarray
    regen_fraction: np.ndarray
    hvac_kwh: np.ndarray
    usable_battery_frac: float


def compute_physics_edge_matrices(
    dist_km: np.ndarray,
    base_speed_kmph: float = 70.0,
    elev_m: np.ndarray | None = None,
    curvature_km_inv: np.ndarray | None = None,
    ambient_temp_c: float = 20.0,
    wind_headwind_kmh: float = 0.0,
    storm_zones: Iterable[tuple[int, int, float]] = (),
    blocked_edges: Iterable[tuple[int, int]] = (),
    offline_stations: Iterable[int] = (),
    params: VehiclePhysicsParams | None = None,
    payload_delivered_frac: float = 0.0,
    soc: float = 0.8,
) -> PhysicsMatrices:
    if params is None:
        params = VehiclePhysicsParams()
    dist = np.asarray(dist_km, dtype=np.float64)
    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError("dist_km must be a square matrix")
    if not np.all(np.isfinite(dist)) or np.any(dist < 0):
        raise ValueError("dist_km must contain finite non-negative distances")
    if base_speed_kmph <= 0:
        raise ValueError("base_speed_kmph must be positive")

    n = dist.shape[0]
    blocked = np.eye(n, dtype=bool)
    storm_sev = np.zeros((n, n), dtype=np.float64)

    for i, j, severity in storm_zones:
        if 0 <= i < n and 0 <= j < n and i != j:
            storm_sev[i, j] = max(
                storm_sev[i, j],
                float(np.clip(severity, 0.0, 1.0)),
            )
    for i, j in blocked_edges:
        if 0 <= i < n and 0 <= j < n:
            blocked[i, j] = True
    for station in offline_stations:
        if 0 <= station < n:
            blocked[:, station] = True
            blocked[station, :] = True

    if elev_m is not None:
        elev = np.asarray(elev_m, dtype=np.float64)
        if elev.shape != (n,):
            raise ValueError(f"elev_m must have shape ({n},)")
        dh_m = elev[None, :] - elev[:, None]
        slope = np.clip(dh_m / np.maximum(dist * 1000.0, 50.0), -0.25, 0.25)
    else:
        elev = np.zeros(n, dtype=np.float64)
        slope = np.zeros((n, n), dtype=np.float64)

    if curvature_km_inv is not None:
        curvature = np.abs(np.asarray(curvature_km_inv, dtype=np.float64))
        if curvature.shape != (n, n):
            raise ValueError(f"curvature_km_inv must have shape ({n}, {n})")
    else:
        curvature = np.zeros((n, n), dtype=np.float64)

    cap = cornering_speed_cap_kmph(curvature, params.grip_dry, storm_sev)
    v_eff = np.maximum(
        np.minimum(base_speed_kmph, cap) / (1.0 + 0.9 * storm_sev),
        5.0,
    )

    mass = params.mass_empty_kg + params.payload_kg * (
        1.0 - float(np.clip(payload_delivered_frac, 0.0, 1.0))
    )
    v_mps = v_eff * KMH_TO_MPS
    grade_angle = np.arcsin(np.clip(slope, -0.25, 0.25))
    crr = rolling_resistance_coeff(
        v_eff, params.crr0, params.crr1
    ) * (1.0 + 0.30 * storm_sev)
    f_rr = crr * mass * G_M_S2 * np.cos(grade_angle)

    rho_ij = 0.5 * (
        air_density_kg_m3(elev[:, None], ambient_temp_c)
        + air_density_kg_m3(elev[None, :], ambient_temp_c)
    )
    v_air = np.maximum(
        v_mps + wind_headwind_kmh * KMH_TO_MPS,
        0.0,
    )
    f_aero = (
        0.5 * rho_ij * params.cd * params.frontal_area_m2 * v_air**2
    )
    f_grade = mass * G_M_S2 * np.sin(grade_angle)
    f_req = f_rr + f_aero + f_grade
    eta_drive = drivetrain_efficiency(v_eff, params)

    distance_m = dist * 1000.0
    energy_traction_j = np.where(
        f_req >= 0.0,
        f_req * distance_m / eta_drive,
        0.0,
    )
    soc_derate = float(np.clip((0.95 - soc) / 0.15, 0.0, 1.0))
    energy_cap_j = (
        params.regen_power_kw * 1000.0
        * distance_m / np.maximum(v_mps, 1.0)
    )
    regen_available_j = np.where(
        f_req < 0.0,
        -f_req * distance_m * params.eta_regen_max,
        0.0,
    )
    regen_j = np.minimum(regen_available_j, energy_cap_j) * soc_derate
    regen_fraction = np.where(
        f_req < -1e-9,
        np.divide(
            regen_j,
            -f_req * distance_m,
            out=np.zeros_like(regen_j),
            where=(-f_req * distance_m) > 1e-9,
        ),
        0.0,
    )

    time_h = dist / np.maximum(v_eff, 1e-6)
    hvac_kw = (
        params.hvac_base_kw
        + params.hvac_per_delta_c_kw
        * abs(params.cabin_temp_c - ambient_temp_c)
    )
    hvac_kwh = np.where(blocked, np.inf, hvac_kw * time_h)
    energy_kwh = np.where(
        blocked,
        np.inf,
        (energy_traction_j - regen_j) / 3.6e6 + hvac_kwh,
    )
    energy_kwh = np.where(
        blocked, np.inf, np.maximum(energy_kwh, 0.02 * dist)
    )
    time_min = np.where(blocked, np.inf, time_h * 60.0)

    return PhysicsMatrices(
        time_min=time_min,
        energy_kwh=energy_kwh,
        effective_speed_kmph=np.where(blocked, np.nan, v_eff),
        slope_pct=slope.astype(np.float32),
        storm_severity=storm_sev.astype(np.float32),
        blocked_mask=blocked,
        traction_force_n=np.where(blocked, np.inf, f_req),
        regen_fraction=regen_fraction.astype(np.float32),
        hvac_kwh=hvac_kwh,
        usable_battery_frac=usable_battery_fraction(
            ambient_temp_c, params
        ),
    )


class TimeDependentTravelTimeModel:
    """Piecewise-linear time-of-day speed profile and sampled FIFO audit."""

    def __init__(self, profile: list[tuple[float, float]]):
        if len(profile) < 2:
            raise ValueError("need at least 2 (minute, km/h) anchors")
        pts = sorted((float(t), float(v)) for t, v in profile)
        if any(v <= 0 for _, v in pts):
            raise ValueError("speeds must be positive")
        if any(pts[i][0] == pts[i - 1][0] for i in range(1, len(pts))):
            raise ValueError("profile times must be unique")
        self._times = np.array([p[0] for p in pts], dtype=np.float64)
        self._speeds = np.array([p[1] for p in pts], dtype=np.float64)

    def speed_at(self, minute: np.ndarray) -> np.ndarray:
        return np.interp(minute, self._times, self._speeds)

    def travel_time_min(
        self, dist_km: float, dep_min: np.ndarray
    ) -> np.ndarray:
        dep = np.asarray(dep_min, dtype=np.float64)
        if dist_km < 0:
            raise ValueError("dist_km must be non-negative")
        arrival = dep + dist_km / np.maximum(self.speed_at(dep), 1e-6) * 60.0
        for _ in range(20):
            midpoint = 0.5 * (dep + arrival)
            updated = (
                dep
                + dist_km / np.maximum(self.speed_at(midpoint), 1e-6) * 60.0
            )
            if np.max(np.abs(updated - arrival), initial=0.0) < 1e-6:
                arrival = updated
                break
            arrival = updated
        return arrival

    def verify_fifo(
        self, dist_km: float = 25.0, grid_min: int = 720
    ) -> bool:
        if grid_min < 2:
            raise ValueError("grid_min must be >= 2")
        departures = np.linspace(0.0, 1440.0, grid_min)
        arrivals = self.travel_time_min(dist_km, departures)
        return bool(np.all(np.diff(arrivals) >= -1e-9))
