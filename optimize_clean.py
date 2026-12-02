"""
optimize.py — Optimizers and report outputs for Smart Insole Sensor Placement
(Normal Pace trials)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
from scipy.optimize import minimize

import data as D

# 1. Settings

RESULTS_SMOOTH_DIR: Path = D.BASE_DIR / "results_smooth"
RESULTS_DIR: Path = RESULTS_SMOOTH_DIR

TRAIN_PACE: str = "NP"                 # Optimize and evaluate on Normal Pace trials only
N_RANGE: Tuple[int, ...] = tuple(range(D.N_MIN, D.N_MAX + 1))
MIN_GAP_CM: float = 1e-3               # Extra spacing buffer between sensor housings (cm)
E_REF_MS: float = 1000.0 * D.MISS_PENALTY_SEC

# Smooth spatial weighting ramp bounds along length y in [0, length_cm]
SMOOTH_HEEL_FULL_FRAC: float = 0.35
SMOOTH_TOE_FULL_FRAC: float = 0.65

# Particle swarm settings shared by multi-sensor search and single-count checks
W_START, W_END = 0.9, 0.4              # Momentum weight starts high and tapers down
C1, C2 = 1.5, 1.5                      # Pull toward personal best and group leader
VMAX_FRAC: float = 0.2                 # Max step speed as a fraction of allowed range

# Sensor counts to draw in optimal_layouts.png and compare with SLSQP
PLOT_NS: Tuple[int, ...] = (3, 4, 5, 8)
SLSQP_NS: Tuple[int, ...] = (4, 6)
# Trade-off weights: W1 = 1 per ms of error, W2 = ms of error one extra sensor is worth
W2_VALUES: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0)

# Chart colors (light background palette)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#a3a29d"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)

PRESETS = {
    "full": dict(seeds=3, particles=100, iters=150,
                 sweep_particles=30, sweep_iters=60,
                 slsqp_starts=10, slsqp_maxiter=100),
    "quick": dict(seeds=1, particles=30, iters=15,
                  sweep_particles=10, sweep_iters=8,
                  slsqp_starts=3, slsqp_maxiter=15),
}


# 2. Parallel Score Evaluation

_DS: Optional[D.InsoleDataset] = None
_TRAIN: Optional[List[D.TrialData]] = None


def _init_worker() -> None:
    """Load the cached Normal Pace dataset once in each worker process."""
    global _DS, _TRAIN
    _DS = D.load_cached_dataset()
    _TRAIN = _DS.get_trials_by_pace(TRAIN_PACE)


def _heel_toe_signals_smooth(
    sensor_pressure_tn: np.ndarray,
    sensor_xy: np.ndarray,
    length_cm: float,
    heel_full_frac: float = SMOOTH_HEEL_FULL_FRAC,
    toe_full_frac: float = SMOOTH_TOE_FULL_FRAC,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build separate heel and toe pressure curves by smoothly blending sensor
    weights from heel (y = 0) to toe (y = length_cm).
    """
    # Compute smooth heel and toe weights across the insole length
    y = np.asarray(sensor_xy[:, 1], dtype=np.float64)
    denom = max(1e-6, (toe_full_frac - heel_full_frac) * length_cm)
    y_heel_zero = toe_full_frac * length_cm
    y_toe_zero = heel_full_frac * length_cm

    w_heel = np.clip((y_heel_zero - y) / denom, 0.0, 1.0)
    w_toe = np.clip((y - y_toe_zero) / denom, 0.0, 1.0)

    # Fall back to the single farthest-back or farthest-forward sensor if a side sums to zero
    if float(w_heel.sum()) < 1e-9:
        w_heel = np.zeros_like(y)
        w_heel[int(np.argmin(y))] = 1.0
    if float(w_toe.sum()) < 1e-9:
        w_toe = np.zeros_like(y)
        w_toe[int(np.argmax(y))] = 1.0

    # Average the weighted sensor signals to get one heel signal and one toe signal
    heel_sig = (sensor_pressure_tn @ w_heel.astype(np.float32)) / float(w_heel.sum())
    toe_sig = (sensor_pressure_tn @ w_toe.astype(np.float32)) / float(w_toe.sum())
    return heel_sig, toe_sig


def score_trial_smooth(
    sensor_xy: np.ndarray,
    trial: D.TrialData,
    ds: D.InsoleDataset,
) -> Dict[str, float]:
    """Score one walking trial using smooth heel-to-toe sensor weighting."""
    # Estimate pressure at each candidate sensor location for left and right feet
    left_pressure_tn = D.sample_virtual_sensor_matrix(trial.raw_left, ds.W_left, sensor_xy, ds.gx, ds.gy)
    right_pressure_tn = D.sample_virtual_sensor_matrix(trial.raw_right, ds.W_right, sensor_xy, ds.gx, ds.gy)

    # Turn those sensor signals into heel and toe curves for each foot
    heel_L, toe_L = _heel_toe_signals_smooth(left_pressure_tn, sensor_xy, ds.length_cm)
    heel_R, toe_R = _heel_toe_signals_smooth(right_pressure_tn, sensor_xy, ds.length_cm)

    # Detect heel-strikes from the heel signal and toe-offs from the toe signal
    hs_L, _ = D.detect_hs_to(trial.t_left, heel_L)
    _, to_L = D.detect_hs_to(trial.t_left, toe_L)
    hs_R, _ = D.detect_hs_to(trial.t_right, heel_R)
    _, to_R = D.detect_hs_to(trial.t_right, toe_R)

    return D.evaluate_event_pools(hs_L, to_L, hs_R, to_R, trial.ground_truth)


def score_layout_smooth(
    sensor_xy: np.ndarray,
    ds: D.InsoleDataset,
    trials: Optional[Sequence[D.TrialData]] = None,
) -> float:
    """Return the mean gait-timing error (ms) for a layout across trials."""
    target_trials = trials if trials is not None else ds.trials
    return float(
        np.mean([score_trial_smooth(sensor_xy, tr, ds)["E_ms"] for tr in target_trials])
    )


def _eval_E(xy_flat: np.ndarray) -> float:
    """Score a flattened sensor layout on the Normal Pace training trials."""
    xy = np.asarray(xy_flat, dtype=np.float64).reshape(-1, 2)
    return score_layout_smooth(xy, _DS, _TRAIN)


class Evaluator:
    """Score batches of layouts across worker processes and track call count."""

    def __init__(self, pool: Pool, workers: int):
        self.pool = pool
        self.workers = workers
        self.nfev = 0

    def __call__(self, layouts: Sequence[np.ndarray]) -> np.ndarray:
        self.nfev += len(layouts)
        chunk = max(1, len(layouts) // (4 * self.workers))
        flat = [np.asarray(l, dtype=np.float64).ravel() for l in layouts]
        return np.asarray(self.pool.map(_eval_E, flat, chunksize=chunk), dtype=np.float64)


# 3. Insole Bounds & Spacing Rules

class Geometry:
    """Keep sensor positions inside the insole and separated so housings do not overlap."""

    def __init__(self, ds: D.InsoleDataset):
        (x_min_cm, x_max_cm), (y_min_cm, y_max_cm) = ds.bounds
        self.lo = np.array([x_min_cm, y_min_cm])
        self.hi = np.array([x_max_cm, y_max_cm])
        self.r = float(ds.sensor_radius_cm)
        self.r_active = float(getattr(ds, "active_radius_cm", self.r))
        self.r_dataset = float(getattr(ds, "dataset_radius_cm", D.SENSOR_RADIUS_CM))
        self.dmin = 2.0 * self.r + MIN_GAP_CM

    def clamp(self, xy: np.ndarray) -> np.ndarray:
        """Clip sensor centers to the allowed rectangle inside the insole."""
        return np.clip(xy, self.lo, self.hi)

    def min_dist(self, xy: np.ndarray) -> float:
        """Return the smallest center-to-center distance between any two sensors."""
        if len(xy) < 2:
            return np.inf
        d = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        return float(d.min())

    def is_feasible(self, xy: np.ndarray) -> bool:
        """Check whether all sensors stay inside bounds and keep minimum spacing."""
        in_box = np.all(xy >= self.lo - 1e-12) and np.all(xy <= self.hi + 1e-12)
        return bool(in_box and self.min_dist(xy) >= self.dmin - 1e-12)

    def repair(self, xy: np.ndarray, rng: np.random.Generator, max_iter: int = 60
               ) -> Tuple[np.ndarray, bool]:
        """Clamp points to the allowed box and push overlapping sensors apart."""
        # Start inside the allowed rectangle
        xy = self.clamp(xy.copy())
        n = len(xy)

        # Iteratively nudge pairs that are closer than dmin apart
        for _ in range(max_iter):
            diff = xy[:, None, :] - xy[None, :, :]
            d = np.linalg.norm(diff, axis=-1)
            a_idx, b_idx = np.where(np.triu(d < self.dmin, k=1))
            if len(a_idx) == 0:
                return xy, True
            for a, b in zip(a_idx, b_idx):
                v = xy[a] - xy[b]
                dist = float(np.hypot(*v))
                if dist < 1e-9:
                    ang = rng.uniform(0, 2 * np.pi)
                    u = np.array([np.cos(ang), np.sin(ang)])
                else:
                    u = v / dist
                push = 0.5 * (self.dmin - dist) + 1e-4
                xy[a] += u * push
                xy[b] -= u * push
            xy = self.clamp(xy)

        return xy, self.is_feasible(xy) if n else True

    def random_layout(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n random non-overlapping sensor positions inside the insole."""
        for _ in range(100):
            pts: List[np.ndarray] = []
            for _ in range(n):
                for _ in range(2000):
                    p = rng.uniform(self.lo, self.hi)
                    if all(np.hypot(*(p - q)) >= self.dmin for q in pts):
                        pts.append(p)
                        break
                else:
                    break
            if len(pts) == n:
                return np.asarray(pts)
        raise RuntimeError(f"Could not place {n} non-overlapping sensors.")

    def overlap_constraints(self, x: np.ndarray) -> np.ndarray:
        """Return squared-distance margins (>= 0 when sensors are far enough apart)."""
        xy = x.reshape(-1, 2)
        a, b = np.triu_indices(len(xy), k=1)
        diff = xy[a] - xy[b]
        return np.sum(diff * diff, axis=1) - self.dmin ** 2

    def overlap_jacobian(self, x: np.ndarray) -> np.ndarray:
        """Return partial derivatives of the spacing margins with respect to sensor coordinates."""
        xy = x.reshape(-1, 2)
        n = len(xy)
        a, b = np.triu_indices(n, k=1)
        diff = xy[a] - xy[b]
        spacing_jac = np.zeros((len(a), 2 * n))
        rows = np.arange(len(a))
        spacing_jac[rows, 2 * a] = 2 * diff[:, 0]
        spacing_jac[rows, 2 * a + 1] = 2 * diff[:, 1]
        spacing_jac[rows, 2 * b] = -2 * diff[:, 0]
        spacing_jac[rows, 2 * b + 1] = -2 * diff[:, 1]
        return spacing_jac


def inertia(it: int, iters: int) -> float:
    """Compute momentum weight for the current iteration."""
    return W_START - (W_START - W_END) * it / max(1, iters - 1)


# 4. Trade-Off & Elbow Helpers

def pareto_front(best: Dict[int, float]) -> List[int]:
    """Return sensor counts N that strictly improve error as N increases."""
    front, best_so_far = [], np.inf
    for n in sorted(best):
        if np.isfinite(best[n]) and best[n] < best_so_far:
            front.append(n)
            best_so_far = best[n]
    return front


def hypervolume(best: Dict[int, float], e_ref: float = E_REF_MS,
                n_ref: float = D.N_MAX + 1) -> float:
    """Compute the covered trade-off area between the front and a worst-case reference."""
    front = pareto_front(best)
    front_area = 0.0
    for i, n in enumerate(front):
        n_next = front[i + 1] if i + 1 < len(front) else n_ref
        front_area += (n_next - n) * max(0.0, e_ref - best[n])
    return front_area


def crowding(front_ns: List[int], best: Dict[int, float]) -> np.ndarray:
    """Measure how isolated each front point is so less crowded choices get favored."""
    front_count = len(front_ns)
    cd = np.zeros(front_count)
    if front_count <= 2:
        return np.full(front_count, np.inf)
    es = np.array([best[n] for n in front_ns])
    ns = np.array(front_ns, dtype=float)
    cd[0] = cd[-1] = np.inf
    e_rng = max(1e-9, es.max() - es.min())
    n_rng = max(1e-9, ns.max() - ns.min())
    for i in range(1, front_count - 1):
        cd[i] = (es[i - 1] - es[i + 1]) / e_rng + (ns[i + 1] - ns[i - 1]) / n_rng
    return cd


def knee_point(front_ns: List[int], best: Dict[int, float]) -> int:
    """Pick the elbow point on the trade-off curve farthest from the straight line between ends."""
    if len(front_ns) <= 2:
        return front_ns[0]
    ns = np.array(front_ns, dtype=float)
    es = np.array([best[n] for n in front_ns])
    norm_counts = (ns - ns.min()) / (ns.max() - ns.min())
    norm_errors = (es - es.min()) / max(1e-9, es.max() - es.min())
    p0, p1 = np.array([norm_counts[0], norm_errors[0]]), np.array([norm_counts[-1], norm_errors[-1]])
    chord = (p1 - p0) / np.linalg.norm(p1 - p0)
    pts = np.column_stack([norm_counts, norm_errors]) - p0
    dist = np.abs(pts[:, 0] * chord[1] - pts[:, 1] * chord[0])
    return int(front_ns[int(np.argmax(dist))])


# 5. Multi-Objective Particle Swarm Optimization (MOPSO)

def run_mopso(ev: Evaluator, geom: Geometry, seed: int, particles: int, iters: int,
              log=print) -> Dict:
    """
    Search across sensor counts (N) and sensor positions (x, y) at the same
    time to find low-error layouts using fewer sensors.
    """
    # Set up initial sensor counts across the allowed range and random valid positions
    rng = np.random.default_rng(seed)
    nmax = D.N_MAX
    n_lo, n_hi = D.N_MIN - 0.49, D.N_MAX + 0.49
    vmax_xy = VMAX_FRAC * (geom.hi - geom.lo)
    vmax_n = VMAX_FRAC * (n_hi - n_lo)

    def n_int(cont_n_arr: np.ndarray) -> np.ndarray:
        return np.clip(np.rint(cont_n_arr), D.N_MIN, D.N_MAX).astype(int)

    cont_n = np.linspace(n_lo, n_hi, particles) + rng.uniform(-0.2, 0.2, particles)
    cont_n = np.clip(cont_n, n_lo, n_hi)
    xy = np.stack([geom.random_layout(nmax, rng) for _ in range(particles)])
    vel_n = np.zeros(particles)
    v_xy = np.zeros_like(xy)

    # Score the initial candidates and record the best layout seen for each N
    nfev0 = ev.nfev
    N = n_int(cont_n)
    E = ev([xy[p, :N[p]] for p in range(particles)])

    pbest_cont_n, pb_xy, pb_E, pbest_n = cont_n.copy(), xy.copy(), E.copy(), N.copy()
    archive: Dict[int, Dict] = {}

    def update_archive(E_, N_, xy_, cont_n_):
        for p in range(particles):
            n = int(N_[p])
            if n not in archive or E_[p] < archive[n]["E"]:
                archive[n] = {"E": float(E_[p]), "xy_full": xy_[p].copy(), "nc": float(n)}

    update_archive(E, N, xy, cont_n)
    history = []

    def record(it):
        best = {n: a["E"] for n, a in archive.items()}
        history.append({
            "iter": it,
            "nfev": ev.nfev - nfev0,
            "hypervolume": hypervolume(best),
            **{f"E_N{n}": best.get(n, np.nan) for n in N_RANGE},
        })

    record(0)

    # Move particles toward personal and front leaders, apply random kicks, and repair layouts
    for it in range(1, iters + 1):
        w = inertia(it - 1, iters)
        best = {n: a["E"] for n, a in archive.items()}
        front = pareto_front(best)
        cd = crowding(front, best)

        i1 = rng.integers(0, len(front), particles)
        i2 = rng.integers(0, len(front), particles)
        pick = np.where(cd[i1] >= cd[i2], i1, i2)
        lead_xy = np.stack([archive[front[front_idx]]["xy_full"] for front_idx in pick])
        leader_cont_n = np.array([archive[front[front_idx]]["nc"] for front_idx in pick])

        r1, r2 = rng.random((particles, 1, 1)), rng.random((particles, 1, 1))
        v_xy = w * v_xy + C1 * r1 * (pb_xy - xy) + C2 * r2 * (lead_xy - xy)
        v_xy = np.clip(v_xy, -vmax_xy, vmax_xy)
        r1n, r2n = rng.random(particles), rng.random(particles)
        vel_n = w * vel_n + C1 * r1n * (pbest_cont_n - cont_n) + C2 * r2n * (leader_cont_n - cont_n)
        vel_n = np.clip(vel_n, -vmax_n, vmax_n)

        new_xy = xy + v_xy
        new_nc = cont_n + vel_n

        # Occasionally nudge N or one sensor position early on to explore more options
        p_mut = 0.5 * (1.0 - it / iters) ** 2
        scale = 1.0 - it / iters
        for p in np.where(rng.random(particles) < p_mut)[0]:
            new_nc[p] += rng.normal(0.0, 2.0 * scale + 0.5)
            mut_sensor_idx = rng.integers(0, nmax)
            new_xy[p, mut_sensor_idx] += rng.normal(0.0, 1.0, 2) * scale * (geom.hi - geom.lo) * 0.25

        hit = (new_nc < n_lo) | (new_nc > n_hi)
        new_nc = np.clip(new_nc, n_lo, n_hi)
        vel_n[hit] = 0.0

        for p in range(particles):
            rep, ok = geom.repair(new_xy[p], rng)
            if ok:
                v_xy[p] = rep - xy[p]
                xy[p] = rep
            else:
                v_xy[p] = 0.0
        cont_n = new_nc
        N = n_int(cont_n)
        E = ev([xy[p, :N[p]] for p in range(particles)])

        # Update personal bests and the per-N archive
        for p in range(particles):
            better_e = E[p] < pb_E[p]
            same_e_fewer_n = (E[p] == pb_E[p]) and (N[p] < pbest_n[p])
            tied = (E[p] == pb_E[p]) and (N[p] == pbest_n[p])
            if better_e or same_e_fewer_n or (tied and rng.random() < 0.5):
                pbest_cont_n[p], pb_xy[p], pb_E[p], pbest_n[p] = (
                    cont_n[p],
                    xy[p].copy(),
                    E[p],
                    N[p],
                )

        update_archive(E, N, xy, cont_n)
        record(it)
        if it % max(1, iters // 10) == 0 or it == iters:
            front_area = history[-1]["hypervolume"]
            log(f"  MOPSO seed {seed}: iter {it:4d}/{iters}  nfev {ev.nfev - nfev0:6d}  "
                f"front N={pareto_front({n: a['E'] for n, a in archive.items()})}  HV={front_area:.0f}")

    layouts = {n: a["xy_full"][:n].copy() for n, a in archive.items()}
    return {
        "seed": seed,
        "best_E": {n: a["E"] for n, a in archive.items()},
        "layouts": layouts,
        "history": pd.DataFrame(history),
        "nfev": ev.nfev - nfev0,
    }


# 6. Single-Objective PSO

def run_pso(ev: Evaluator, geom: Geometry, n: int, seed: int, particles: int,
            iters: int) -> Dict:
    """Run a standard swarm search for a fixed number of sensors n."""
    # Start random valid layouts for a fixed sensor count n
    rng = np.random.default_rng(seed)
    vmax = VMAX_FRAC * (geom.hi - geom.lo)
    xy = np.stack([geom.random_layout(n, rng) for _ in range(particles)])
    v = np.zeros_like(xy)
    nfev0 = ev.nfev
    E = ev(list(xy))
    pb_xy, pb_E = xy.copy(), E.copy()
    g = int(np.argmin(pb_E))
    hist = [(ev.nfev - nfev0, float(pb_E[g]))]

    # Update velocities, repair positions, and track the best layout found
    for it in range(iters):
        w = inertia(it, iters)
        r1, r2 = rng.random((particles, 1, 1)), rng.random((particles, 1, 1))
        v = w * v + C1 * r1 * (pb_xy - xy) + C2 * r2 * (pb_xy[g] - xy)
        v = np.clip(v, -vmax, vmax)
        new_xy = xy + v
        for p in range(particles):
            rep, ok = geom.repair(new_xy[p], rng)
            if ok:
                v[p] = rep - xy[p]
                xy[p] = rep
            else:
                v[p] = 0.0
        E = ev(list(xy))
        better = E < pb_E
        pb_xy[better], pb_E[better] = xy[better], E[better]
        g = int(np.argmin(pb_E))
        hist.append((ev.nfev - nfev0, float(pb_E[g])))

    return {"N": n, "E": float(pb_E[g]), "xy": pb_xy[g].copy(),
            "history": np.array(hist), "nfev": ev.nfev - nfev0}


# 7. Multi-Start SLSQP Comparison

def _slsqp_job(args: Tuple) -> Dict:
    """Run one gradient-based local optimization start inside a worker."""
    # Unpack settings and set up a small cache so repeated points are not re-scored
    n, x0, maxiter, fd_eps, start_id = args
    geom = Geometry(_DS)
    nfev = [0]
    cache: Dict[bytes, float] = {}
    history: List[Tuple[int, float]] = []

    def f(x: np.ndarray) -> float:
        key = np.asarray(x, dtype=np.float64).tobytes()
        if key not in cache:
            nfev[0] += 1
            cache[key] = _eval_E(x)
        return cache[key]

    def callback(xk: np.ndarray) -> None:
        history.append((nfev[0], f(xk)))

    # Run SLSQP with box bounds and non-overlap spacing constraints
    E0 = f(x0)
    history.append((nfev[0], E0))
    bounds = [(geom.lo[0], geom.hi[0]), (geom.lo[1], geom.hi[1])] * n
    t0 = time.perf_counter()
    res = minimize(
        f, x0, method="SLSQP", bounds=bounds,
        constraints=[{"type": "ineq", "fun": geom.overlap_constraints,
                      "jac": geom.overlap_jacobian}],
        callback=callback,
        options={"maxiter": maxiter, "ftol": 1e-4, "eps": fd_eps},
    )
    runtime = time.perf_counter() - t0

    # Measure final error and check if any boundary or spacing rule was violated
    x = np.asarray(res.x)
    g = geom.overlap_constraints(x)
    box_viol = float(np.max(np.r_[0.0, geom.lo[0] - x[0::2], x[0::2] - geom.hi[0],
                                  geom.lo[1] - x[1::2], x[1::2] - geom.hi[1]]))
    return {
        "N": n, "start": start_id, "E0": E0, "E_final": f(x),
        "nfev": nfev[0], "nit": int(res.nit), "runtime_s": runtime,
        "success": bool(res.success), "message": str(res.message),
        "max_overlap_violation_cm2": float(max(0.0, -g.min())) if len(g) else 0.0,
        "max_box_violation_cm": box_viol,
        "feasible": bool(geom.is_feasible(x.reshape(-1, 2))),
        "xy": x.reshape(-1, 2), "history": np.array(history),
    }


def run_slsqp(pool: Pool, geom: Geometry, ns: Sequence[int], starts: int,
              maxiter: int, seed: int, fd_eps: float = 0.05) -> List[Dict]:
    """Launch multiple random starting layouts for SLSQP across the worker pool."""
    rng = np.random.default_rng(seed)
    jobs = [(n, geom.random_layout(n, rng).ravel(), maxiter, fd_eps, s)
            for n in ns for s in range(starts)]
    return pool.map(_slsqp_job, jobs, chunksize=1)


# 8. Normal Pace Layout Evaluation

def evaluate_np_layouts(ds: D.InsoleDataset, layouts: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Evaluate candidate layouts across all Normal Pace trials and summarize participant-level errors."""
    trials = ds.get_trials_by_pace(TRAIN_PACE)
    rows = []
    for name, xy in layouts.items():
        scores = pd.DataFrame(
            [{"patient": tr.patient_id, **score_trial_smooth(xy, tr, ds)} for tr in trials]
        )
        by_patient = scores.groupby("patient")["E_ms"].mean()
        rows.append({
            "layout": name,
            "N": len(xy),
            "pace": TRAIN_PACE,
            "n_trials": len(scores),
            "n_participants": int(scores["patient"].nunique()),
            "E_mean_ms": float(scores["E_ms"].mean()),
            "E_sd_across_participants_ms": float(by_patient.std(ddof=1)),
            "E_worst_participant_ms": float(by_patient.max()),
            "HS_ms": float(scores["HS_ms"].mean()),
            "TO_ms": float(scores["TO_ms"].mean()),
            "Step_ms": float(scores["Step_ms"].mean()),
            "Stride_ms": float(scores["Stride_ms"].mean()),
        })
    return pd.DataFrame(rows)


# 9. Figures

def _style(ax) -> None:
    """Apply consistent axis borders, gridlines, and tick styling to a plot."""
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color="#e6e5e0", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_pareto(path: Path, best: Dict[int, float], seed_bests: List[Dict[int, float]],
                sweep: Optional[Dict[int, float]], baseline_E: float, knee: int) -> None:
    """Plot error versus sensor count, comparing MOPSO, single-N PSO, and the 32-sensor baseline."""
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=200)
    _style(ax)
    ns = sorted(best)
    front = set(pareto_front(best))

    # Show spread across random seeds when multiple seeds were run
    if len(seed_bests) > 1:
        lo = [min(sb.get(n, np.inf) for sb in seed_bests) for n in ns]
        hi = [max(sb.get(n, -np.inf) for sb in seed_bests) for n in ns]
        ax.vlines(ns, lo, hi, color=BLUE, alpha=0.35, linewidth=4,
                  label=f"MOPSO spread over {len(seed_bests)} seeds")

    # Plot MOPSO results, single-N sweep, 32-sensor reference line, and elbow callout
    ax.plot(ns, [best[n] for n in ns], color=BLUE, linewidth=2, zorder=3)
    ax.scatter([n for n in ns if n in front], [best[n] for n in ns if n in front],
               s=40, color=BLUE, edgecolor="white", linewidth=1.5, zorder=4,
               label="MOPSO Pareto front")
    dom = [n for n in ns if n not in front]
    if dom:
        ax.scatter(dom, [best[n] for n in dom], s=40, facecolor="white", edgecolor=BLUE,
                   linewidth=1.5, zorder=4, label="Best for N (dominated)")

    if sweep:
        sn = sorted(sweep)
        ax.plot(sn, [sweep[n] for n in sn], color=ORANGE, linewidth=2, linestyle="--",
                marker="o", markersize=4, zorder=2, label="Single-objective PSO (check)")

    ax.axhline(baseline_E, color=INK2, linewidth=1, linestyle=":", zorder=1)
    ax.text(D.N_MAX + 0.3, baseline_E, f"All 32 real sensors\n{baseline_E:.1f} ms",
            color=INK2, fontsize=8, va="center", ha="left")

    ax.scatter([knee], [best[knee]], s=220, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=5)
    ax.annotate(f"Elbow: N = {knee}, E = {best[knee]:.1f} ms", (knee, best[knee]),
                xytext=(30, 70), textcoords="offset points", fontsize=9, color=INK,
                arrowprops=dict(arrowstyle="-", color=INK, linewidth=0.8))

    ax.set_xticks(list(N_RANGE))
    ax.set_xlim(D.N_MIN - 0.5, D.N_MAX + 2.8)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Number of sensors, N", color=INK2)
    ax.set_ylabel("Gait-timing RMSE, E (ms)", color=INK2)
    ax.set_title("Accuracy vs. sensor count (trained on Normal Pace)",
                 loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(0.86, 1.0))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_layouts(path: Path, ds: D.InsoleDataset, layouts: Dict[int, np.ndarray],
                 best: Dict[int, float], geom: Geometry) -> None:
    """Draw selected sensor layouts over the mean Normal Pace insole pressure map."""
    ns = [n for n in PLOT_NS if n in layouts]
    heat = ds.mean_pressure_map(TRAIN_PACE)
    heat = np.ma.masked_where(~ds.insole_mask, heat)
    w, l, r = ds.width_cm, ds.length_cm, ds.sensor_radius_cm

    fig, axes = plt.subplots(1, len(ns), figsize=(2.6 * len(ns) + 0.8, 6.2), dpi=200,
                             squeeze=False)
    im = None
    for ax, n in zip(axes[0], ns):
        # Draw pressure heatmap, insole outline, allowed box, and reference sensors
        im = ax.imshow(heat, origin="lower", extent=(0, w, 0, l), cmap=SEQ_BLUE,
                       aspect="equal", interpolation="bilinear")
        ax.plot(ds.outline_cm[:, 0], ds.outline_cm[:, 1], ".", color=MUTED, markersize=0.6)
        ax.add_patch(Rectangle((0, 0), w, l, fill=False, edgecolor=INK2, linewidth=1))
        ax.add_patch(Rectangle(tuple(geom.lo), *(geom.hi - geom.lo), fill=False,
                               edgecolor=INK2, linewidth=0.7, linestyle=":"))
        ax.scatter(ds.sensor_xy_left[:, 0], ds.sensor_xy_left[:, 1], marker="+", s=14,
                   color=INK2, linewidth=0.7, zorder=3)

        # Draw each chosen sensor's outer housing and active sensing circle
        r_act = float(getattr(ds, "active_radius_cm", r))
        for x, y in layouts[n]:
            ax.add_patch(Circle((x, y), r, facecolor=ORANGE, alpha=0.55,
                                edgecolor="white", linewidth=1.5, zorder=4))
            if abs(r_act - r) > 1e-6:
                ax.add_patch(Circle((x, y), r_act, facecolor=ORANGE, alpha=0.90,
                                    edgecolor=INK, linestyle="--", linewidth=0.8, zorder=5))

        chk = D.check_constraints(layouts[n], w, l, r)
        ax.set_title(f"N = {n}\nE = {best[n]:.1f} ms", fontsize=10, color=INK)
        ax.text(0.5, -0.06, f"min edge gap {10 * (chk['min_center_dist_cm'] - 2 * r):.2f} mm\n"
                f"feasible: {'yes' if chk['feasible'] else 'NO'}",
                transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color=INK2)
        ax.set_xlim(-0.3, w + 0.3)
        ax.set_ylim(-0.3, l + 0.3)
        ax.set_xticks([0, w])
        ax.set_xticklabels(["0", f"{w:.1f}"], fontsize=7, color=INK2)
        ax.set_yticks([0, l])
        ax.set_yticklabels(["heel", "toe"], fontsize=7, color=INK2)
        for spine in ax.spines.values():
            spine.set_visible(False)

    cbar = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.6, pad=0.02)
    cbar.set_label("Mean NP pressure (ADC counts)", fontsize=8, color=INK2)
    cbar.ax.tick_params(labelsize=7, colors=INK2)
    cbar.outline.set_visible(False)
    fig.suptitle("Optimal layouts (orange outer = housing radius r_outer, dashed inner = active r_active; "
                 "+ = 32 real sensors; dotted box = r_outer ≤ x ≤ w−r_outer, r_outer ≤ y ≤ l−r_outer)",
                 fontsize=8.5, color=INK2, y=0.99)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(path: Path, mopso_runs: List[Dict], pso: Dict[int, Dict],
                     slsqp: List[Dict]) -> None:
    """Plot how error improves with function evaluations across MOPSO, PSO, and SLSQP."""
    ns = list(SLSQP_NS)
    fig, axes = plt.subplots(1, len(ns) + 1, figsize=(5.0 * (len(ns) + 1), 4.3), dpi=200)

    # Compare error curves for each selected sensor count N
    for ax, n in zip(axes, ns):
        _style(ax)
        for i, run in enumerate(mopso_runs):
            h = run["history"]
            col = f"E_N{n}"
            ok = h[col].notna()
            ax.step(h.loc[ok, "nfev"], h.loc[ok, col], where="post", color=BLUE, linewidth=2,
                    alpha=1.0 if i == 0 else 0.45,
                    label="MOPSO (best at this N; evals over all N)" if i == 0 else None)
        if n in pso:
            hist_arr = pso[n]["history"]
            ax.step(hist_arr[:, 0], hist_arr[:, 1], where="post", color=ORANGE, linewidth=2,
                    label=f"PSO, N = {n} only")
        runs = [s for s in slsqp if s["N"] == n]
        for j, s in enumerate(runs):
            hist_arr = s["history"]
            ax.plot(hist_arr[:, 0], hist_arr[:, 1], color=AQUA, linewidth=1, alpha=0.8,
                    label="SLSQP iterates (one line per start; dot = final)" if j == 0 else None)
            ax.scatter(hist_arr[-1, 0], hist_arr[-1, 1], s=16, color=AQUA, edgecolor="white",
                       linewidth=1, zorder=4)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Function evaluations (log scale)", color=INK2)
        ax.set_ylabel("E (ms, log scale)", color=INK2)
        ax.set_title(f"N = {n}", loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=7.5, loc="upper right")

    # Plot overall front coverage across iterations for each MOPSO seed
    ax = axes[-1]
    _style(ax)
    for i, run in enumerate(mopso_runs):
        h = run["history"]
        ax.plot(h["nfev"], h["hypervolume"], color=BLUE, linewidth=2,
                alpha=1.0 if i == 0 else 0.45,
                label=f"MOPSO seed {run['seed']}")
    ax.set_xlabel("Function evaluations", color=INK2)
    ax.set_ylabel("Hypervolume (sensor·ms)", color=INK2)
    ax.set_title("MOPSO front quality", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# 10. Main Pipeline

def main() -> None:
    """Run the full Normal Pace optimization, evaluation, CSV/JSON exports, and plots."""
    # Parse command-line options and prepare the output folder
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--quick", action="store_true", help="tiny budgets for a smoke test")
    ap.add_argument("--seeds", type=int, help="number of independent MOPSO runs")
    ap.add_argument("--particles", type=int)
    ap.add_argument("--iters", type=int)
    ap.add_argument("--slsqp-starts", type=int)
    ap.add_argument("--skip-sweep", action="store_true", help="skip the PSO-per-N check")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=RESULTS_SMOOTH_DIR)
    args = ap.parse_args()

    global RESULTS_DIR
    RESULTS_DIR = args.out

    cfg = dict(PRESETS["quick" if args.quick else "full"])
    for k in ("seeds", "particles", "iters", "slsqp_starts"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    log_lines: List[str] = []

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_lines.append(msg)

    # Load the cached Normal Pace dataset and print basic geometry and training counts
    ds = D.load_cached_dataset()
    geom = Geometry(ds)
    train = ds.get_trials_by_pace(TRAIN_PACE)
    log(f"Config: {cfg} | workers={args.workers}")
    log(f"Insole w={ds.width_cm:.3f} cm, l={ds.length_cm:.3f} cm, "
        f"r_outer={geom.r:.3f} cm (D={20*geom.r:.2f} mm), "
        f"r_active={geom.r_active:.3f} cm (D={20*geom.r_active:.2f} mm), "
        f"r_dataset={geom.r_dataset:.3f} cm; "
        f"training on {len(train)} {TRAIN_PACE} trials "
        f"({len({t.patient_id for t in train})} participants)")

    # Run MOPSO seeds, optional per-N PSO check, and multi-start SLSQP in parallel
    with Pool(args.workers, initializer=_init_worker) as pool:
        ev = Evaluator(pool, args.workers)

        mopso_runs = []
        for seed_idx in range(cfg["seeds"]):
            t0 = time.perf_counter()
            run = run_mopso(ev, geom, seed=seed_idx, particles=cfg["particles"], iters=cfg["iters"], log=log)
            run["runtime_s"] = time.perf_counter() - t0
            mopso_runs.append(run)
            log(f"MOPSO seed {seed_idx}: {run['nfev']} evals in {run['runtime_s']:.1f} s")

        best: Dict[int, float] = {}
        layouts: Dict[int, np.ndarray] = {}
        for run in mopso_runs:
            for n, e in run["best_E"].items():
                if n not in best or e < best[n]:
                    best[n], layouts[n] = e, run["layouts"][n]
        front = pareto_front(best)
        knee = knee_point(front, best)

        pso: Dict[int, Dict] = {}
        if not args.skip_sweep:
            t0 = time.perf_counter()
            for n in N_RANGE:
                pso[n] = run_pso(ev, geom, n, seed=100 + n,
                                 particles=cfg["sweep_particles"], iters=cfg["sweep_iters"])
                log(f"  PSO N={n:2d}: E={pso[n]['E']:.2f} ms  (MOPSO {best.get(n, np.nan):.2f})")
            log(f"PSO sweep done in {time.perf_counter() - t0:.1f} s")

        t0 = time.perf_counter()
        slsqp = run_slsqp(pool, geom, SLSQP_NS, cfg["slsqp_starts"], cfg["slsqp_maxiter"], seed=7)
        log(f"SLSQP: {len(slsqp)} starts in {time.perf_counter() - t0:.1f} s")

    # Compute weighted sensor-count choices and evaluate layouts on Normal Pace trials
    weight_rows = []
    for w2 in W2_VALUES:
        f = {n: 1.0 * best[n] + w2 * n for n in front}
        n_star = min(f, key=f.get)
        weight_rows.append({"W1": 1.0, "W2_ms_per_sensor": w2, "N_star": n_star,
                            "E_star_ms": best[n_star], "f_star": f[n_star]})
    weights_df = pd.DataFrame(weight_rows)

    eval_layouts = {f"MOPSO N={n}": layouts[n] for n in sorted(layouts)}
    eval_layouts["All 32 real sensors (reference)"] = ds.sensor_xy_left
    np_eval_df = evaluate_np_layouts(ds, eval_layouts)
    np_eval_df["on_pareto_front"] = np_eval_df["N"].isin(front) & np_eval_df["layout"].str.startswith("MOPSO")
    np_eval_df["is_elbow"] = np_eval_df["layout"] == f"MOPSO N={knee}"
    if hasattr(D, "score_raw_baseline"):
        baseline_E = float(D.score_raw_baseline(ds, trials=train)["E_ms"])
    else:
        baseline_E = float(np_eval_df.query("layout.str.startswith('All 32')",
                                            engine="python")["E_mean_ms"].iloc[0])

    # Save result tables, optimal layouts JSON, figures, and run log
    np_eval_df.to_csv(out / "np_layout_evaluation.csv", index=False, float_format="%.3f")
    weights_df.to_csv(out / "weight_sweep.csv", index=False, float_format="%.3f")

    front_rows = []
    for n in sorted(best):
        chk = D.check_constraints(layouts[n], ds.width_cm, ds.length_cm, ds.sensor_radius_cm)
        seed_es = [r["best_E"].get(n, np.nan) for r in mopso_runs]
        front_rows.append({
            "N": n, "E_ms": best[n], "on_pareto_front": n in front, "is_elbow": n == knee,
            "E_seed_min_ms": np.nanmin(seed_es), "E_seed_max_ms": np.nanmax(seed_es),
            "PSO_check_E_ms": pso[n]["E"] if n in pso else np.nan,
            "feasible": chk["feasible"], "min_center_dist_cm": chk["min_center_dist_cm"],
        })
    pd.DataFrame(front_rows).to_csv(out / "mopso_front.csv", index=False, float_format="%.3f")

    slsqp_df = pd.DataFrame([{k: v for k, v in s.items() if k not in ("xy", "history")} for s in slsqp])
    slsqp_df.to_csv(out / "slsqp_runs.csv", index=False, float_format="%.3f")

    perf_rows = [{"method": f"MOPSO seed {r['seed']}", "N": "2–16", "nfev": r["nfev"],
                  "runtime_s": r["runtime_s"], "best_E_ms": np.nan} for r in mopso_runs]
    for n in SLSQP_NS:
        n_runs_df = slsqp_df[slsqp_df["N"] == n]
        perf_rows.append({"method": "SLSQP (multi-start)", "N": n, "nfev": int(n_runs_df["nfev"].sum()),
                          "runtime_s": float(n_runs_df["runtime_s"].sum()),
                          "best_E_ms": float(n_runs_df["E_final"].min())})
        if n in pso:
            perf_rows.append({"method": "PSO (single N)", "N": n, "nfev": pso[n]["nfev"],
                              "runtime_s": np.nan, "best_E_ms": pso[n]["E"]})
        perf_rows.append({"method": "MOPSO (combined seeds)", "N": n, "nfev": np.nan,
                          "runtime_s": np.nan, "best_E_ms": best.get(n, np.nan)})
    pd.DataFrame(perf_rows).to_csv(out / "algorithm_performance.csv", index=False, float_format="%.3f")

    with open(out / "optimal_layouts.json", "w") as fh:
        json.dump({"units": "cm, left-insole frame (x: 0..w, y: 0=heel..l)",
                   "pace": TRAIN_PACE,
                   "width_cm": ds.width_cm, "length_cm": ds.length_cm,
                   "sensor_radius_cm": ds.sensor_radius_cm, "active_radius_cm": geom.r_active,
                   "dataset_radius_cm": geom.r_dataset, "elbow_N": knee, "pareto_front_N": front,
                   "layouts": {str(n): {"E_ms": best[n], "xy": layouts[n].round(4).tolist()}
                               for n in sorted(layouts)}}, fh, indent=2)

    plot_pareto(out / "pareto_front.png", best, [r["best_E"] for r in mopso_runs],
                {n: p["E"] for n, p in pso.items()}, baseline_E, knee)
    plot_layouts(out / "optimal_layouts.png", ds, layouts, best, geom)
    plot_convergence(out / "convergence_comparison.png", mopso_runs, pso, slsqp)

    log("\n=== Summary ===")
    log(f"Pareto front N: {front} | elbow N* = {knee} (E = {best[knee]:.2f} ms) | "
        f"32-sensor reference E = {baseline_E:.2f} ms")
    log("Weight sweep (W1 = 1, W2 = ms per sensor): " +
        ", ".join(f"W2={r['W2_ms_per_sensor']:g}→N*={r['N_star']}" for r in weight_rows))
    for n in SLSQP_NS:
        n_runs_df = slsqp_df[slsqp_df["N"] == n]
        log(f"SLSQP N={n}: final E {n_runs_df['E_final'].min():.1f}–{n_runs_df['E_final'].max():.1f} ms over "
            f"{len(n_runs_df)} starts (MOPSO {best.get(n, np.nan):.1f}); "
            f"feasible {int(n_runs_df['feasible'].sum())}/{len(n_runs_df)}")
    summary_cols = ["layout", "E_mean_ms", "HS_ms", "TO_ms", "Step_ms", "Stride_ms"]
    log("Normal Pace E (ms):\n" + np_eval_df[summary_cols].round(1).to_string(index=False))
    log(f"Total runtime {time.perf_counter() - t_start:.1f} s. Outputs in {out}")
    (out / "run_log.txt").write_text("\n".join(log_lines) + "\n")


if __name__ == "__main__":
    main()