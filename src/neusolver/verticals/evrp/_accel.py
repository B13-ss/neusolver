"""Compiled hot-path acceleration layer for NeuSolver EVRPTW-NL.

Priority order:
1. Optional Numba ``@njit(fastmath=True, cache=True)`` when installed.
2. Automatically compiled C++20 shared library (``_fast_kernel.cpp``) via ``g++ -O3``.
3. Contiguous NumPy fallback (always available).
"""
from __future__ import annotations

import ctypes
import logging
import shutil
import subprocess
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_CPP_SRC = _THIS_DIR / "_fast_kernel.cpp"
_SO_PATH = _THIS_DIR / "_fast_kernel.so"

_LIB: ctypes.CDLL | None = None
BACKEND_NAME = "numpy"

try:
    from numba import njit  # type: ignore[import-not-found]
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[no-redef]
        def decorator(fn):
            return fn
        return decorator if args and callable(args[0]) is False else (args[0] if args else decorator)


def _try_load_cpp_kernel() -> ctypes.CDLL | None:
    if not _CPP_SRC.exists():
        return None
    if not _SO_PATH.exists() or _SO_PATH.stat().st_mtime < _CPP_SRC.stat().st_mtime:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            return None
        try:
            subprocess.run(
                [compiler, "-std=c++20", "-O3", "-march=native", "-shared", "-fPIC",
                 str(_CPP_SRC), "-o", str(_SO_PATH)],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=30,
            )
        except Exception as exc:  # pragma: no cover - defensive fallback
            logger.debug("C++ kernel compilation skipped: %s", exc)
            return None
    try:
        lib = ctypes.CDLL(str(_SO_PATH))
        lib.build_distance_matrix.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.build_distance_matrix.restype = None

        lib.find_best_2opt_dist.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.find_best_2opt_dist.restype = ctypes.c_int32

        lib.delta_2opt_dist_o1.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.delta_2opt_dist_o1.restype = ctypes.c_double

        lib.delta_relocate_dist_o1.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.delta_relocate_dist_o1.restype = ctypes.c_double
        lib.find_best_or_opt_dist.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.find_best_or_opt_dist.restype = ctypes.c_int32

        lib.delta_swap_dist_o1.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.delta_swap_dist_o1.restype = ctypes.c_double

        lib.delta_2opt_star_dist_o1.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
        ]
        lib.delta_2opt_star_dist_o1.restype = ctypes.c_double
        return lib
    except Exception as exc:  # pragma: no cover
        logger.debug("C++ kernel loading failed: %s", exc)
        return None


_LIB = _try_load_cpp_kernel()
if _LIB is not None:
    BACKEND_NAME = "cpp20-ctypes"
elif HAS_NUMBA:
    BACKEND_NAME = "numba-njit"


def compute_distance_and_grade_matrices(
    x: np.ndarray,
    y: np.ndarray,
    elev: np.ndarray,
    road_factor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute contiguous float64 distance (km) and grade (m/m) matrices."""
    xc = np.ascontiguousarray(x, dtype=np.float64)
    yc = np.ascontiguousarray(y, dtype=np.float64)
    ec = np.ascontiguousarray(elev, dtype=np.float64)
    n = xc.shape[0]
    dist = np.empty((n, n), dtype=np.float64)
    grade = np.empty((n, n), dtype=np.float64)

    if _LIB is not None:
        _LIB.build_distance_matrix(
            xc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            yc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ec.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n),
            ctypes.c_double(road_factor),
            dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            grade.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        return dist, grade

    dx = xc[None, :] - xc[:, None]
    dy = yc[None, :] - yc[:, None]
    dist = np.hypot(dx, dy) * road_factor
    np.fill_diagonal(dist, 0.0)
    horiz_m = np.maximum(dist * 1000.0, 1.0)
    grade = (ec[None, :] - ec[:, None]) / horiz_m
    np.fill_diagonal(grade, 0.0)
    return np.ascontiguousarray(dist), np.ascontiguousarray(grade)


def fast_find_best_2opt(
    dist: np.ndarray,
    route_arr: np.ndarray,
    depot_idx: int,
    ready: np.ndarray,
    due: np.ndarray,
    service: np.ndarray,
    speed_kmpm: float,
    max_route_min: float,
    eps: float = 1e-8,
) -> tuple[int, int, float] | None:
    """Find best time-window-feasible 2-opt reversal move using the compiled kernel."""
    rlen = route_arr.shape[0]
    if rlen < 2:
        return None
    n_nodes = dist.shape[0]
    if _LIB is not None:
        best_i = ctypes.c_int32(-1)
        best_j = ctypes.c_int32(-1)
        best_delta = ctypes.c_double(0.0)
        rc = np.ascontiguousarray(route_arr, dtype=np.int32)
        found = _LIB.find_best_2opt_dist(
            dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(n_nodes),
            rc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ctypes.c_int32(rlen),
            ctypes.c_int32(depot_idx),
            ready.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            due.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            service.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_double(speed_kmpm),
            ctypes.c_double(max_route_min),
            ctypes.c_double(eps),
            ctypes.byref(best_i),
            ctypes.byref(best_j),
            ctypes.byref(best_delta),
        )
        if found:
            return int(best_i.value), int(best_j.value), float(best_delta.value)
        return None

    # Contiguous NumPy fallback
    b_delta = -eps
    bi = bj = -1
    for i in range(rlen - 1):
        prev_n = depot_idx if i == 0 else int(route_arr[i - 1])
        ni = int(route_arr[i])
        d_prev_i = float(dist[prev_n, ni])
        for j in range(i + 1, rlen):
            nj = int(route_arr[j])
            next_n = depot_idx if j == rlen - 1 else int(route_arr[j + 1])
            delta = (float(dist[prev_n, nj]) + float(dist[ni, next_n])) - (d_prev_i + float(dist[nj, next_n]))
            if delta < b_delta:
                b_delta = delta
                bi, bj = i, j
    return (bi, bj, b_delta) if bi >= 0 else None


def fast_delta_2opt_dist(
    dist: np.ndarray,
    prev_node: int,
    node_i: int,
    node_j: int,
    next_node: int,
) -> float:
    if _LIB is not None:
        return float(_LIB.delta_2opt_dist_o1(
            dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(dist.shape[0]),
            ctypes.c_int32(prev_node),
            ctypes.c_int32(node_i),
            ctypes.c_int32(node_j),
            ctypes.c_int32(next_node),
        ))
    return float(
        (dist[prev_node, node_j] + dist[node_i, next_node])
        - (dist[prev_node, node_i] + dist[node_j, next_node])
    )


def fast_delta_relocate_dist(
    dist: np.ndarray,
    src_prev: int,
    node_u: int,
    src_next: int,
    dst_prev: int,
    dst_next: int,
) -> float:
    if _LIB is not None:
        return float(_LIB.delta_relocate_dist_o1(
            dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(dist.shape[0]),
            ctypes.c_int32(src_prev),
            ctypes.c_int32(node_u),
            ctypes.c_int32(src_next),
            ctypes.c_int32(dst_prev),
            ctypes.c_int32(dst_next),
        ))
    rem = dist[src_prev, src_next] - dist[src_prev, node_u] - dist[node_u, src_next]
    ins = dist[dst_prev, node_u] + dist[node_u, dst_next] - dist[dst_prev, dst_next]
    return float(rem + ins)


def fast_find_best_or_opt(
    dist: np.ndarray,
    route_arr: np.ndarray,
    depot_idx: int,
    ready: np.ndarray,
    due: np.ndarray,
    service: np.ndarray,
    speed_kmpm: float,
    max_route_min: float,
    max_seg_len: int = 3,
    eps: float = 1e-8,
) -> tuple[int, int, int, float] | None:
    """Find best time-window-feasible intra-route Or-opt move (chain len 1..max_seg_len)."""
    rlen = route_arr.shape[0]
    if rlen < 2 or _LIB is None:
        return None
    bs = ctypes.c_int32(-1)
    bl = ctypes.c_int32(-1)
    bi = ctypes.c_int32(-1)
    bd = ctypes.c_double(0.0)
    rc = np.ascontiguousarray(route_arr, dtype=np.int32)
    found = _LIB.find_best_or_opt_dist(
        dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int32(dist.shape[0]),
        rc.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(rlen),
        ctypes.c_int32(depot_idx),
        ready.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        due.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        service.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_double(speed_kmpm),
        ctypes.c_double(max_route_min),
        ctypes.c_int32(max_seg_len),
        ctypes.c_double(eps),
        ctypes.byref(bs),
        ctypes.byref(bl),
        ctypes.byref(bi),
        ctypes.byref(bd),
    )
    if found:
        return int(bs.value), int(bl.value), int(bi.value), float(bd.value)
    return None


def fast_delta_swap_dist(
    dist: np.ndarray,
    pa: int, u: int, qa: int,
    pb: int, v: int, qb: int,
) -> float:
    if _LIB is not None:
        return float(_LIB.delta_swap_dist_o1(
            dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(dist.shape[0]),
            ctypes.c_int32(pa), ctypes.c_int32(u), ctypes.c_int32(qa),
            ctypes.c_int32(pb), ctypes.c_int32(v), ctypes.c_int32(qb),
        ))
    old_d = dist[pa, u] + dist[u, qa] + dist[pb, v] + dist[v, qb]
    new_d = dist[pa, v] + dist[v, qa] + dist[pb, u] + dist[u, qb]
    return float(new_d - old_d)


def fast_delta_2opt_star_dist(
    dist: np.ndarray, a1: int, a2: int, b1: int, b2: int,
) -> float:
    if _LIB is not None:
        return float(_LIB.delta_2opt_star_dist_o1(
            dist.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            ctypes.c_int32(dist.shape[0]),
            ctypes.c_int32(a1), ctypes.c_int32(a2),
            ctypes.c_int32(b1), ctypes.c_int32(b2),
        ))
    return float((dist[a1, b2] + dist[b1, a2]) - (dist[a1, a2] + dist[b1, b2]))
