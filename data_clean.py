"""
data.py — Data preparation, CAD SVG parsing, continuous pressure-field
interpolation, gait-event scoring, and caching for Smart Insole Sensor
Placement (Normal Pace trials).
"""

from __future__ import annotations

import json
import pickle
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.ndimage import convolve
from scipy.spatial import Delaunay

# 1. File Paths & Dataset Scope Constants

BASE_DIR: Path = Path(__file__).resolve().parent
DATASET_DIR: Path = BASE_DIR / "insole-gaitrite-dataset"
SVG_LEFT_PATH: Path = DATASET_DIR / "sensors_map_left.svg"
SVG_RIGHT_PATH: Path = DATASET_DIR / "sensors_map_right.svg"
CACHE_PATH: Path = BASE_DIR / "cache_insole_data.pkl"

EXCLUDED_PATIENTS: Tuple[int, ...] = (18, 22)
PATIENT_IDS: Tuple[str, ...] = tuple(
    f"P{i}" for i in range(1, 25) if i not in EXCLUDED_PATIENTS
)
TARGET_PACE: str = "NP"
TRIALS_PER_PERSON: int = 3             # Only use the first 3 Normal Pace trials for each patient in the dataset

# 2. Hardware, Geometry & Optimization Constants

# Values were taken from the dataset study or taken from the CAD SVGs (sensors_map_left.svg / sensors_map_right.svg) included in the study
FS_HZ: float = 64.0                    
NUM_REAL_SENSORS: int = 32             
PX_PER_CM: float = 96.0 / 2.54         

INSOLE_WIDTH_CM: float = 8.933  
INSOLE_LENGTH_CM: float = 27.540       
DATASET_SENSOR_RADIUS_CM: float = 0.840

# Sensor dimensions of our sensors. Values taken from the datasheet of the sensor.
SENSOR_OUTER_DIAMETER_MM: float = 18.30         # Physical diameter of sensor
SENSOR_ACTIVE_DIAMETER_MM: float = 14.68        # Diameter of sensor which actively detects force
SENSOR_OUTER_RADIUS_CM: float = (SENSOR_OUTER_DIAMETER_MM / 2.0) / 10.0         # 0.915 cm
SENSOR_ACTIVE_RADIUS_CM: float = (SENSOR_ACTIVE_DIAMETER_MM / 2.0) / 10.0       # 0.734 cm

SENSOR_RADIUS_CM: float = SENSOR_OUTER_RADIUS_CM # Alias kept for compatibility with optimize.py 

N_MIN: int = 2
N_MAX: int = 16

# Continuous pressure-grid resolution (~2.3 mm x 3.5 mm per cell)
GRID_NX: int = 40                      
GRID_NY: int = 80                      
RBF_SMOOTHING: float = 1e-2            # smoothing factor to prevent overfitting of pressure gradients

# Gait-event detection, gait-cycle checks & RMSE scoring hyperparameters
THRESH_FRAC: float = 0.10              # 10% threshold for heel-strike and toe-off detection
MIN_PHASE_SEC: float = 0.12            # Debounce threshold of 120 ms
MIN_EVENT_GAP_SEC: float = 0.25        # Minimum gap to prevent double-counting of heel-strikes or toe-offs
MAX_STANCE_SEC: float = 3.00           # Max stance duration to prevent stray detections from artificially extending detection intervals
MATCH_WINDOW_SEC: float = 0.30         
MISS_PENALTY_SEC: float = 0.50         # Penalty per missed event instead of leaving the event undefined or skipped


# 3. Data Containers

@dataclass
class GroundTruth:
    """Reference timing measurements from GAITRite for a single walking trial."""
    pt_code: str
    gait_id: int
    foot: np.ndarray            # 0 = Left, 1 = Right
    first_contact: np.ndarray   # Heel-strike times (s)
    last_contact: np.ndarray    # Toe-off times (s)
    step_time: np.ndarray       # GAITRite Step_time (s), 0.0 if undefined
    stride_time: np.ndarray     # GAITRite Stride_time (s), 0.0 if undefined


@dataclass
class TrialData:
    """Preprocessed single Normal Pace walking trial."""
    trial_id: str
    patient_id: str             # Patient ID from 1 through 24 (excluding P18, P22)
    pace: str                   # "NP"
    t_left: np.ndarray          # Aligned timestamps (s)
    t_right: np.ndarray         # Aligned timestamps (s)
    raw_left: np.ndarray        # Baseline-subtracted 32-sensor matrix
    raw_right: np.ndarray       # Baseline-subtracted 32-sensor matrix
    ground_truth: GroundTruth


@dataclass
class InsoleDataset:
    """Complete Normal Pace dataset bundle cached to disk for loading in optimize.py."""
    gx: np.ndarray              # 1D x-grid coordinates (cm)
    gy: np.ndarray              # 1D y-grid coordinates (cm)
    width_cm: float             # Exact width (8.933 cm)
    length_cm: float            # Exact length (27.540 cm)
    sensor_radius_cm: float     # Outer package radius for constraints
    active_radius_cm: float     # Centered active sensing radius
    dataset_radius_cm: float    # True dataset CAD pad radius 
    sensor_xy_left: np.ndarray  # Canonical coords for Left insole
    sensor_xy_right: np.ndarray # Canonical coords (mirrored to Left frame)
    outline_cm: np.ndarray      # Sampled contour for plotting
    insole_mask: np.ndarray     # Boolean (GRID_NY, GRID_NX) convex-hull mask
    W_left: np.ndarray          # Interpolation weights 
    W_right: np.ndarray         # Interpolation weights 
    trials: List[TrialData]

    @property
    def bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Box bounds for clamping. Ensures sensors cannot be centered on the edge of the insole where it would extend beyond the insole."""
        r = self.sensor_radius_cm
        return (r, self.width_cm - r), (r, self.length_cm - r)

    def get_trials_by_pace(self, pace: str = TARGET_PACE) -> List[TrialData]:
        """Return all trials matching the requested pace (defaults to 'NP')."""
        target = pace.upper()
        return [tr for tr in self.trials if tr.pace.upper() == target]

    def mean_pressure_map(self, pace: str = TARGET_PACE) -> np.ndarray:
        """Compute average 2D Normal Pace pressure map for heatmap plots."""
        subset = self.get_trials_by_pace(pace) or self.trials
        accum = np.zeros((len(self.gy), len(self.gx)), dtype=np.float64)
        total_frames = 0
        weights_left_flat = self.W_left.reshape(-1, NUM_REAL_SENSORS).T
        weights_right_flat = self.W_right.reshape(-1, NUM_REAL_SENSORS).T
        for tr in subset:
            accum += np.maximum(tr.raw_left @ weights_left_flat, 0.0).sum(0).reshape(accum.shape)
            accum += np.maximum(tr.raw_right @ weights_right_flat, 0.0).sum(0).reshape(accum.shape)
            total_frames += len(tr.raw_left) + len(tr.raw_right)
        return accum / max(1, total_frames)

    def to_cache_dict(self) -> Dict[str, object]:
        """Serialize to plain Python so Pickle can run independent of module installations."""
        return asdict(self)

    @classmethod
    def from_cache_dict(cls, payload: Dict[str, object]) -> "InsoleDataset":
        """Rebuild InsoleDataset from cache."""
        trials = [
            TrialData(
                trial_id=tr["trial_id"],
                patient_id=tr["patient_id"],
                pace=tr["pace"],
                t_left=tr["t_left"],
                t_right=tr["t_right"],
                raw_left=tr["raw_left"],
                raw_right=tr["raw_right"],
                ground_truth=GroundTruth(**tr["ground_truth"]),
            )
            for tr in payload["trials"]
            if tr.get("pace", TARGET_PACE).upper() == TARGET_PACE
        ]
        return cls(
            gx=payload["gx"],
            gy=payload["gy"],
            width_cm=payload["width_cm"],
            length_cm=payload["length_cm"],
            sensor_radius_cm=payload["sensor_radius_cm"],
            active_radius_cm=payload.get("active_radius_cm", SENSOR_ACTIVE_RADIUS_CM),
            dataset_radius_cm=payload.get("dataset_radius_cm", DATASET_SENSOR_RADIUS_CM),
            sensor_xy_left=payload["sensor_xy_left"],
            sensor_xy_right=payload["sensor_xy_right"],
            outline_cm=payload["outline_cm"],
            insole_mask=payload["insole_mask"],
            W_left=payload["W_left"],
            W_right=payload["W_right"],
            trials=trials,
        )


# 4. CAD SVG Sensor & Outline Parser

# Compile statements are used to extract raw numeric data from SVG file path strings
_BEZIER_RE = re.compile(
    r"([mM])\s*([-\d.eE]+),([-\d.eE]+)\s*([cC])\s*"
    r"([-\d.eE]+),([-\d.eE]+)\s+([-\d.eE]+),([-\d.eE]+)\s+([-\d.eE]+),([-\d.eE]+)"
)
_MIRROR_RE = re.compile(
    r"matrix\(\s*-1\s*,\s*0\s*,\s*0\s*,\s*1\s*,\s*([-\d.eE]+)\s*,\s*0\s*\)"
)


def _sample_cubic_bezier(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, n: int = 25
) -> np.ndarray:
    """Evaluate a cubic Bezier segment at n evenly spaced parameter values."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (
        ((1.0 - t) ** 3) * p0
        + 3.0 * ((1.0 - t) ** 2) * t * p1
        + 3.0 * (1.0 - t) * (t ** 2) * p2
        + (t ** 3) * p3
    )


def parse_sensors_svg(
    svg_path: str | Path,
    mirror_x: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """
    Parse sensors_map_left.svg or sensors_map_right.svg.
    Determines location and size of the 32 sensors in the reference dataset from the sensor maps.
    Returns (xy_cm, outline_cm, width_cm, length_cm, dataset_radius_cm).
    """
    tree = ET.parse(svg_path)
    root = tree.getroot()

    # Find the mirror transform (if any) and the <g> layer holding the CAD paths
    mirror_x_offset: Optional[float] = None
    geom_parent: Optional[ET.Element] = None
    for elem in root.iter():
        if elem.tag.split("}")[-1] == "g":
            if "transform" in elem.attrib:
                m = _MIRROR_RE.search(elem.attrib["transform"])
                if m:
                    mirror_x_offset = float(m.group(1))
            if sum(1 for c in elem if c.tag.split("}")[-1] == "path") > 100:
                geom_parent = elem

    if geom_parent is None:
        raise ValueError(f"Could not locate geometry <g> layer in {svg_path}.")

    # Read each path to collect sensor circles and sample insole outline curves
    circles: List[Tuple[float, float, float]] = []
    outline_segs: List[np.ndarray] = []
    r_px_exact = 31.74799  # Exact pad radius in 96-DPI CAD paths (8.400 mm)

    for elem in geom_parent:
        if elem.tag.split("}")[-1] != "path":
            continue
        path_id_match = re.search(r"(\d+)", elem.attrib.get("id", "0"))
        path_id = int(path_id_match.group(1)) if path_id_match else 0
        m = _BEZIER_RE.match(elem.attrib.get("d", "").strip())
        if not m:
            continue

        x0, y0 = float(m.group(2)), float(m.group(3))
        curve_cmd = m.group(4)
        vals = [float(m.group(i)) for i in range(5, 11)]

        if path_id < 390:
            if (
                curve_cmd == "c"
                and abs(vals[1]) < 1e-3
                and (abs(vals[0] + 12.84086) < 0.1 or abs(vals[0] + 17.53393) < 0.1)
            ):
                circle_x = (mirror_x_offset - x0) if mirror_x_offset is not None else x0
                circle_y = y0 + r_px_exact
                circles.append((circle_x, circle_y, r_px_exact))
        else:
            p0 = np.array([x0, y0], dtype=np.float64)
            if curve_cmd == "c":
                p1 = p0 + np.array(vals[0:2])
                p2 = p0 + np.array(vals[2:4])
                p3 = p0 + np.array(vals[4:6])
            else:
                p1 = np.array(vals[0:2])
                p2 = np.array(vals[2:4])
                p3 = np.array(vals[4:6])
            seg = _sample_cubic_bezier(p0, p1, p2, p3, n=25)
            if mirror_x_offset is not None:
                seg[:, 0] = mirror_x_offset - seg[:, 0]
            outline_segs.append(seg)

    circles_arr = np.asarray(circles, dtype=np.float64)
    outline_px = np.vstack(outline_segs)

    # Pull numeric sensor ID labels (0-31) and their text coordinates from the SVG
    labels: List[Tuple[int, float, float]] = []
    for elem in root.iter():
        if elem.tag.split("}")[-1] == "text":
            txt = "".join(elem.itertext()).strip()
            if txt.isdigit():
                text_x = float(elem.attrib["x"])
                text_y = float(elem.attrib["y"])
                labels.append((int(txt), text_x, text_y))

    if len(circles_arr) != NUM_REAL_SENSORS or len(labels) != NUM_REAL_SENSORS:
        raise ValueError(
            f"{svg_path}: expected {NUM_REAL_SENSORS} circles & labels, "
            f"found {len(circles_arr)} circles and {len(labels)} labels."
        )

    # Pair each sensor label with its nearest circle center
    xy_px = np.zeros((NUM_REAL_SENSORS, 2), dtype=np.float64)
    used = set()
    for sensor_idx, text_x, text_y in labels:
        dists = np.hypot(circles_arr[:, 0] - (text_x + 12.0), circles_arr[:, 1] - (text_y - 12.0))
        best = int(np.argmin(dists))
        if best in used:
            raise ValueError(f"{svg_path}: duplicate circle match for sensor {sensor_idx}.")
        used.add(best)
        xy_px[sensor_idx] = circles_arr[best, :2]

    # Shift coordinates to the outline origin, convert pixels to cm, and flip y so 0 is the heel
    x_min, x_max = float(outline_px[:, 0].min()), float(outline_px[:, 0].max())
    y_min, y_max = float(outline_px[:, 1].min()), float(outline_px[:, 1].max())
    width_cm = (x_max - x_min) / PX_PER_CM
    length_cm = (y_max - y_min) / PX_PER_CM
    radius_cm = float(np.mean(circles_arr[:, 2])) / PX_PER_CM

    xy_cm = np.column_stack([
        (xy_px[:, 0] - x_min) / PX_PER_CM,
        (y_max - xy_px[:, 1]) / PX_PER_CM,
    ])
    outline_cm = np.column_stack([
        (outline_px[:, 0] - x_min) / PX_PER_CM,
        (y_max - outline_px[:, 1]) / PX_PER_CM,
    ])

    if mirror_x:
        xy_cm[:, 0] = width_cm - xy_cm[:, 0]
        outline_cm[:, 0] = width_cm - outline_cm[:, 0]

    return xy_cm, outline_cm, width_cm, length_cm, radius_cm


# 5. Load Walking Trials & Synchronize Clocks

def load_gaitrite(csv_path: str | Path) -> GroundTruth:
    """Read a GAITRite CSV and return an object containing reference gait data."""
    df = pd.read_csv(csv_path, sep=";")
    if df.empty:
        raise ValueError(f"Empty GAITRite file: {csv_path}")

    df = df.sort_values("FirstContact").reset_index(drop=True)
    return GroundTruth(
        pt_code=str(df["PT_Code"].iloc[0]) if "PT_Code" in df.columns else "",
        gait_id=int(df["Gait_Id"].iloc[0]) if "Gait_Id" in df.columns else -1,
        foot=df["Foot"].to_numpy(dtype=np.int32),
        first_contact=df["FirstContact"].to_numpy(dtype=np.float64),
        last_contact=df["LastContact"].to_numpy(dtype=np.float64),
        step_time=df["Step_time"].fillna(0.0).to_numpy(dtype=np.float64),
        stride_time=df["Stride_time"].fillna(0.0).to_numpy(dtype=np.float64),
    )


def load_insole_csv(
    csv_path: str | Path, offset_seconds: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load insole pressure data, align timestamps to the GAITRite clock, and remove
    per-sensor baseline offset.
    """
    df = pd.read_csv(csv_path)
    pressure_cols = [f"PressureSensor {i}" for i in range(NUM_REAL_SENSORS)]
    pressure_raw = df[pressure_cols].to_numpy(dtype=np.float32)

    # Subtract each sensor's 5th-percentile resting baseline and clamp negative noise to 0
    baseline = np.percentile(pressure_raw, 5, axis=0, keepdims=True).astype(np.float32)
    pressure_zeroed = np.maximum(0.0, pressure_raw - baseline)

    # Convert 64 Hz frame numbers to seconds and shift by the clock sync offset
    t_aligned = np.arange(len(df), dtype=np.float64) / FS_HZ - float(offset_seconds)
    return t_aligned, pressure_zeroed


# 6. Precompute Continuous Weight Grid 

def build_active_disk_kernel(
    r_active_cm: float,
    r_dataset_cm: float,
    grid_step_x: float,
    grid_step_y: float,
) -> Optional[np.ndarray]:
    """
    Builds a normalized 2D circular averaging mask for any incremental active 
    sensing area when a target active radius is larger than the reference dataset 
    pad radius.

    Returns None when the active radius does not exceed the dataset radius.
    """
    # Skip extra smoothing if the active radius is no larger than the dataset pad radius
    if r_active_cm <= r_dataset_cm + 1e-6:
        return None

    # Compute the extra radius needed and build a grid of x/y offsets around zero
    r_eff = float(np.sqrt(r_active_cm**2 - r_dataset_cm**2))
    rx = max(1, int(np.ceil(r_eff / grid_step_x)))
    ry = max(1, int(np.ceil(r_eff / grid_step_y)))
    kernel_dx, kernel_dy = np.meshgrid(
        np.arange(-rx, rx + 1) * grid_step_x,
        np.arange(-ry, ry + 1) * grid_step_y,
    )

    # Keep points inside that extra circle and normalize the weights so they sum to 1
    mask = (kernel_dx**2 + kernel_dy**2) <= r_eff**2
    if not np.any(mask):
        return None
    kernel = mask.astype(np.float32)
    return kernel / kernel.sum()


def build_rbf_projection(
    sensor_xy: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    r_active_cm: float = SENSOR_ACTIVE_RADIUS_CM,
    r_dataset_cm: float = DATASET_SENSOR_RADIUS_CM,
    smoothing: float = RBF_SMOOTHING,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Precompute a lookup grid of thin-plate spline weights from the 32 reference
    sensors so pressure values anywhere on the insole can be estimated quickly.

    Points outside the 32-sensor region are zeroed out, and if the active sensing
    radius is larger than the dataset pad radius, the weights are smoothed over
    that extra circular area ahead of time.
    """
    # Flatten the 2D insole grid into a list of (x, y) points
    GX, GY = np.meshgrid(gx, gy)
    grid_pts = np.column_stack([GX.ravel(), GY.ravel()])

    # Fit thin-plate spline weights from the 32 sensors and evaluate them across the grid
    rbf_basis = RBFInterpolator(
        sensor_xy,
        np.eye(NUM_REAL_SENSORS, dtype=np.float64),
        kernel="thin_plate_spline",
        smoothing=smoothing,
    )
    rbf_weights = rbf_basis(grid_pts).astype(np.float32)

    # Zero out grid points that fall outside the 32-sensor convex hull
    hull = Delaunay(sensor_xy)
    inside = hull.find_simplex(grid_pts) >= 0
    rbf_weights[~inside, :] = 0.0

    shape = (len(gy), len(gx))
    weights_3d = rbf_weights.reshape(*shape, NUM_REAL_SENSORS)

    # Convolve with the extra circular kernel if an active-area expansion is needed
    disk_kernel = build_active_disk_kernel(
        r_active_cm=r_active_cm,
        r_dataset_cm=r_dataset_cm,
        grid_step_x=float(gx[1] - gx[0]),
        grid_step_y=float(gy[1] - gy[0]),
    )
    if disk_kernel is not None:
        weights_3d = convolve(weights_3d, disk_kernel[:, :, None], mode="constant", cval=0.0)

    return weights_3d, inside.reshape(shape)


# 7. Virtual Sensor Sampling, Gait-Cycle Checks & Layout Scoring

def sample_virtual_sensor_matrix(
    P_32: np.ndarray,
    rbf_weights: np.ndarray,
    sensor_xy: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
) -> np.ndarray:
    """
    Estimate pressure over time at each candidate sensor location by blending
    the precomputed weight grid around each point. Output values are
    clamped to be non-negative for every time step and virtual sensor.
    """
    # Convert sensor (x, y) positions into grid indices and clamp them inside the grid
    grid_ny, grid_nx = rbf_weights.shape[0], rbf_weights.shape[1]
    grid_step_x = gx[1] - gx[0]
    grid_step_y = gy[1] - gy[0]

    grid_col_float = np.clip((sensor_xy[:, 0] - gx[0]) / grid_step_x, 0.0, grid_nx - 1.0001)
    grid_row_float = np.clip((sensor_xy[:, 1] - gy[0]) / grid_step_y, 0.0, grid_ny - 1.0001)

    # Find the surrounding grid cell corner and fractional weights for bilinear interpolation
    x0 = grid_col_float.astype(np.int32)
    y0 = grid_row_float.astype(np.int32)
    interp_wx = (grid_col_float - x0).astype(np.float32)[:, None]
    interp_wy = (grid_row_float - y0).astype(np.float32)[:, None]

    # Blend the 4 neighbor weights for each sensor and multiply by the pressure time series
    sensor_weights = (                                       # (N, 32)
        (1.0 - interp_wy) * (1.0 - interp_wx) * rbf_weights[y0, x0]
        + (1.0 - interp_wy) * interp_wx * rbf_weights[y0, x0 + 1]
        + interp_wy * (1.0 - interp_wx) * rbf_weights[y0 + 1, x0]
        + interp_wy * interp_wx * rbf_weights[y0 + 1, x0 + 1]
    )
    return np.maximum(P_32 @ sensor_weights.T, 0.0)


def sample_virtual_sensors(
    P_32: np.ndarray,
    rbf_weights: np.ndarray,
    sensor_xy: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
) -> np.ndarray:
    """
    Add up the virtual sensor pressure signals at each time step to get a
    single total pressure curve across the candidate layout.
    """
    return sample_virtual_sensor_matrix(P_32, rbf_weights, sensor_xy, gx, gy).sum(axis=1)


def detect_hs_to(
    t: np.ndarray,
    signal: np.ndarray,
    thresh_frac: float = THRESH_FRAC,
    min_phase_sec: float = MIN_PHASE_SEC,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detect heel-strike and toe-off times with sub-sample interpolation."""
    # Set a threshold at a fraction of the 5th-to-95th percentile signal range
    lo = float(np.percentile(signal, 5))
    hi = float(np.percentile(signal, 95))
    if hi - lo < 1e-3:
        return np.empty(0), np.empty(0)

    thresh = lo + thresh_frac * (hi - lo)
    state = signal >= thresh

    # Flip short threshold flickers back so brief noise does not look like a gait phase
    min_samples = max(1, int(round(min_phase_sec * FS_HZ)))
    changed = True
    while changed:
        changed = False
        edges = np.where(np.diff(state.astype(np.int8)) != 0)[0] + 1
        for start_idx, end_idx in zip(np.r_[0, edges], np.r_[edges, len(state)]):
            if (end_idx - start_idx) < min_samples and start_idx > 0 and end_idx < len(state):
                state[start_idx:end_idx] = not state[start_idx]
                changed = True
                break

    # Find rising (heel-strike) and falling (toe-off) transitions and interpolate exact times
    diffs = np.diff(state.astype(np.int8))
    hs_idx = np.where(diffs == 1)[0]
    to_idx = np.where(diffs == -1)[0]

    def _interp_crossings(idxs: np.ndarray) -> np.ndarray:
        if len(idxs) == 0:
            return np.empty(0, dtype=np.float64)
        y0 = signal[idxs]
        y1 = signal[idxs + 1]
        denom = np.where(y1 != y0, y1 - y0, 1.0)
        frac = np.clip((thresh - y0) / denom, 0.0, 1.0)
        return t[idxs] + frac * (t[idxs + 1] - t[idxs])

    return _interp_crossings(hs_idx), _interp_crossings(to_idx)


def sanitize_crossings(
    times: np.ndarray,
    min_gap_sec: float = MIN_EVENT_GAP_SEC,
) -> np.ndarray:
    """Remove duplicate crossings closer than min_gap_sec on the same foot to prevent repeat detection."""
    sorted_times = np.sort(np.asarray(times, dtype=np.float64))
    if len(sorted_times) <= 1:
        return sorted_times
    kept = [float(sorted_times[0])]
    for val in sorted_times[1:]:
        if float(val) - kept[-1] >= min_gap_sec:
            kept.append(float(val))
    return np.asarray(kept, dtype=np.float64)


def match_stance_pair(
    true_hs: float,
    true_to: float,
    hs_pool: np.ndarray,
    to_pool: np.ndarray,
    max_window: float = MATCH_WINDOW_SEC,
    miss_penalty: float = MISS_PENALTY_SEC,
    max_stance_sec: float = MAX_STANCE_SEC,
) -> Tuple[float, float, float, float]:
    """
    Match a ground-truth heel-strike and toe-off pair to detected crossings
    within the allowed time window while checking that toe-off follows
    heel-strike within a valid stance duration.
    """
    # Match the ground-truth heel-strike time to the closest valid detected heel-strike
    matched_hs, hs_err_sec = _match_nearest(
        true_hs, hs_pool, max_window=max_window, miss_penalty=miss_penalty
    )

    # Narrow toe-off candidates to crossings after heel-strike within a valid stance time
    if np.isfinite(matched_hs):
        ordered_to = to_pool[(to_pool > matched_hs) & ((to_pool - matched_hs) <= max_stance_sec)]
        candidate_to = ordered_to if len(ordered_to) > 0 else to_pool[to_pool > matched_hs]
    else:
        candidate_to = to_pool

    # Match the ground-truth toe-off time and reject the pair if stance duration is out of range
    matched_to, to_err_sec = _match_nearest(
        true_to, candidate_to, max_window=max_window, miss_penalty=miss_penalty
    )

    if np.isfinite(matched_hs) and np.isfinite(matched_to):
        stance_dt = matched_to - matched_hs
        if stance_dt <= 0.0 or stance_dt > max_stance_sec:
            matched_to, to_err_sec = np.nan, miss_penalty

    return matched_hs, hs_err_sec, matched_to, to_err_sec


def _match_nearest(
    true_time: float,
    est_times: np.ndarray,
    max_window: float = MATCH_WINDOW_SEC,
    miss_penalty: float = MISS_PENALTY_SEC,
) -> Tuple[float, float]:
    """
    Find the closest detected event time to a ground-truth event and return
    its timing error if it falls inside the matching window, or a miss penalty
    otherwise.
    """
    if len(est_times) == 0:
        return np.nan, miss_penalty
    idx = int(np.argmin(np.abs(est_times - true_time)))
    err = float(est_times[idx] - true_time)
    if abs(err) <= max_window:
        return float(est_times[idx]), err
    return np.nan, miss_penalty


def evaluate_event_pools(
    hs_L: np.ndarray,
    to_L: np.ndarray,
    hs_R: np.ndarray,
    to_R: np.ndarray,
    gt: GroundTruth,
) -> Dict[str, float]:
    """
    Compare detected timings for heel-strike, toe-off,
    step time, stride time, and their combined score against 
    ground truth timings for RMSE calculations.
    """
    # Clean up duplicate/chatter crossings separately for left and right heel-strike and toe-off
    hs_left_clean = sanitize_crossings(hs_L)
    to_left_clean = sanitize_crossings(to_L)
    hs_right_clean = sanitize_crossings(hs_R)
    to_right_clean = sanitize_crossings(to_R)

    # Match each ground-truth strike/lift-off and collect step and stride timing errors
    num_gt_events = len(gt.foot)
    est_hs = np.full(num_gt_events, np.nan, dtype=np.float64)
    hs_errs, to_errs, step_errs, stride_errs = [], [], [], []

    for i in range(num_gt_events):
        h_pool, t_pool = (
            (hs_left_clean, to_left_clean) if gt.foot[i] == 0 else (hs_right_clean, to_right_clean)
        )
        matched_hs, hs_err_sec, _, to_err_sec = match_stance_pair(
            float(gt.first_contact[i]),
            float(gt.last_contact[i]),
            h_pool,
            t_pool,
        )
        est_hs[i] = matched_hs
        hs_errs.append(hs_err_sec)
        to_errs.append(to_err_sec)

        if i >= 1 and gt.step_time[i] > 0:
            est_step = est_hs[i] - est_hs[i - 1]
            step_errs.append(
                (est_step - gt.step_time[i]) if np.isfinite(est_step) else MISS_PENALTY_SEC
            )
        if i >= 2 and gt.stride_time[i] > 0:
            est_stride = est_hs[i] - est_hs[i - 2]
            stride_errs.append(
                (est_stride - gt.stride_time[i]) if np.isfinite(est_stride) else MISS_PENALTY_SEC
            )

    # Convert timing errors into RMSE (in ms) for each metric and combine them into E_ms
    rmse_hs = float(np.sqrt(np.mean(np.square(hs_errs)))) * 1000.0
    rmse_to = float(np.sqrt(np.mean(np.square(to_errs)))) * 1000.0
    rmse_step = float(np.sqrt(np.mean(np.square(step_errs)))) * 1000.0 if step_errs else 0.0
    rmse_stride = float(np.sqrt(np.mean(np.square(stride_errs)))) * 1000.0 if stride_errs else 0.0
    e_total = float(np.sqrt(0.25 * (rmse_hs**2 + rmse_to**2 + rmse_step**2 + rmse_stride**2)))

    return {
        "E_ms": e_total,
        "HS_ms": rmse_hs,
        "TO_ms": rmse_to,
        "Step_ms": rmse_step,
        "Stride_ms": rmse_stride,
    }


def _evaluate_signals(
    t_left: np.ndarray,
    sig_left: np.ndarray,
    t_right: np.ndarray,
    sig_right: np.ndarray,
    gt: GroundTruth,
) -> Dict[str, float]:
    """Compare left/right summed pressure signals to ground truth."""
    hs_L, to_L = detect_hs_to(t_left, sig_left)
    hs_R, to_R = detect_hs_to(t_right, sig_right)
    return evaluate_event_pools(hs_L, to_L, hs_R, to_R, gt)


def check_constraints(
    sensor_xy: np.ndarray,
    width_cm: float = INSOLE_WIDTH_CM,
    length_cm: float = INSOLE_LENGTH_CM,
    sensor_radius_cm: float = SENSOR_OUTER_RADIUS_CM,
) -> Dict[str, float | bool]:
    """Verify all mathematical programming constraints on a candidate sensor layout."""
    xy = np.asarray(sensor_xy, dtype=np.float64).reshape(-1, 2)
    n = len(xy)
    r = sensor_radius_cm

    # Check that all sensor centers stay inside the insole bounds inset by r
    in_bounds = bool(
        np.all(xy[:, 0] >= r - 1e-9)
        and np.all(xy[:, 0] <= width_cm - r + 1e-9)
        and np.all(xy[:, 1] >= r - 1e-9)
        and np.all(xy[:, 1] <= length_cm - r + 1e-9)
    )

    # Compute the smallest center-to-center spacing between any pair of sensors
    if n >= 2:
        diff = xy[:, None, :] - xy[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)
        np.fill_diagonal(dist_matrix, np.inf)
        min_pair_dist_cm = float(dist_matrix.min())
    else:
        min_pair_dist_cm = float("inf")

    no_overlap = bool(min_pair_dist_cm >= 2.0 * r - 1e-9)
    valid_n = bool(N_MIN <= n <= N_MAX)
    return {
        "feasible": valid_n and in_bounds and no_overlap,
        "valid_N": valid_n,
        "in_bounds": in_bounds,
        "no_overlap": no_overlap,
        "min_center_dist_cm": min_pair_dist_cm,
        "required_min_dist_cm": 2.0 * r,
    }


def score_raw_trial(trial: TrialData) -> Dict[str, float]:
    """
    Score the unmodified 32-sensor trial data directly against GAITRite
    ground truth without virtual sensor interpolation or spatial smoothing.
    """
    sig_L = trial.raw_left.sum(axis=1)
    sig_R = trial.raw_right.sum(axis=1)
    return _evaluate_signals(trial.t_left, sig_L, trial.t_right, sig_R, trial.ground_truth)


def score_raw_baseline(
    dataset: InsoleDataset,
    trials: Optional[Sequence[TrialData]] = None,
) -> Dict[str, float]:
    """
    Average the timing error metrics across Normal Pace trials for the raw 32-sensor
    data to serve as a reference baseline for sparse layouts.
    """
    target_trials = trials if trials is not None else dataset.trials
    if not target_trials:
        raise ValueError("No trials provided to score_raw_baseline().")
    per_trial = [score_raw_trial(tr) for tr in target_trials]
    keys = ("E_ms", "HS_ms", "TO_ms", "Step_ms", "Stride_ms")
    return {k: float(np.mean([res[k] for res in per_trial])) for k in keys}


# 8. Multi-Patient Trial Discovery, Build & Cache

def discover_trials(
    dataset_dir: str | Path = DATASET_DIR,
    patient_ids: Sequence[str] = PATIENT_IDS,
    pace: str = TARGET_PACE,
    trials_per_person: int = TRIALS_PER_PERSON,
) -> List[Dict[str, str | Path]]:
    """
    Look for Normal Pace walking trials in the dataset directory and return a list of trial specifications.
    """
    root = Path(dataset_dir)
    specs: List[Dict[str, str | Path]] = []

    # Loop through patients to find numbered Normal Pace trial folders
    for pid in patient_ids:
        pace_dir = root / pid / pace
        if not pace_dir.is_dir():
            continue

        subfolders = sorted(
            (d for d in pace_dir.iterdir() if d.is_dir() and d.name.isdigit()),
            key=lambda d: int(d.name),
        )

        # Keep up to trials_per_person valid folders that have all required CSV and JSON files
        kept = 0
        for folder in subfolders:
            if kept >= trials_per_person:
                break
            sub = folder.name
            l_csv = folder / "L.csv"
            r_csv = folder / "R.csv"
            gr_csv = folder / "gaitrite_test.csv"
            sync_file = folder / "sync_auto.json"

            if not (l_csv.exists() and r_csv.exists() and gr_csv.exists() and sync_file.exists()):
                continue

            specs.append({
                "trial_id": f"{pid}/{pace}/{sub}",
                "patient_id": pid,
                "pace": pace,
                "L_csv": l_csv,
                "R_csv": r_csv,
                "gaitrite_csv": gr_csv,
                "sync_json": sync_file,
            })
            kept += 1

    if not specs:
        raise FileNotFoundError(
            f"No valid {pace} trials found under {root}. Expected "
            f"P1..P24/{pace}/{{1,2,...}}/ containing L.csv, R.csv, "
            "gaitrite_test.csv, and sync_auto.json."
        )
    return specs


def build_dataset(
    dataset_dir: str | Path = DATASET_DIR,
    svg_left: str | Path = SVG_LEFT_PATH,
    svg_right: str | Path = SVG_RIGHT_PATH,
    cache_path: str | Path = CACHE_PATH,
    patient_ids: Sequence[str] = PATIENT_IDS,
    pace: str = TARGET_PACE,
    outer_radius_cm: float = SENSOR_OUTER_RADIUS_CM,
    active_radius_cm: float = SENSOR_ACTIVE_RADIUS_CM,
) -> InsoleDataset:
    """Preprocess all discovered Normal Pace patient trials once and save to cache_path."""
    # Parse left and right CAD SVGs and check that insole dimensions match
    xy_L, outline_cm, width_cm, length_cm, dataset_radius_cm = parse_sensors_svg(
        svg_left, mirror_x=False
    )
    xy_R, _, w_R, l_R, _ = parse_sensors_svg(svg_right, mirror_x=True)

    if abs(width_cm - w_R) > 0.05 or abs(length_cm - l_R) > 0.05:
        raise ValueError(
            f"Left/Right SVG mismatch: ({width_cm:.3f}, {length_cm:.3f}) vs ({w_R:.3f}, {l_R:.3f})"
        )

    # Build the coordinate grid and precompute spline weight maps and the insole mask
    gx = np.linspace(0.0, width_cm, GRID_NX)
    gy = np.linspace(0.0, length_cm, GRID_NY)

    weights_left, mask_L = build_rbf_projection(
        xy_L, gx, gy, r_active_cm=active_radius_cm, r_dataset_cm=dataset_radius_cm
    )
    weights_right, mask_R = build_rbf_projection(
        xy_R, gx, gy, r_active_cm=active_radius_cm, r_dataset_cm=dataset_radius_cm
    )
    insole_mask = mask_L | mask_R

    # Load synchronized insole pressure files and GAITRite ground truth for each NP trial
    trial_specs = discover_trials(dataset_dir, patient_ids=patient_ids, pace=pace)
    trials: List[TrialData] = []
    for spec in trial_specs:
        with open(spec["sync_json"], "r", encoding="utf-8") as f:
            sync = json.load(f)

        t_L, P_L = load_insole_csv(spec["L_csv"], sync["L"]["offset_seconds"])
        t_R, P_R = load_insole_csv(spec["R_csv"], sync["R"]["offset_seconds"])
        gt = load_gaitrite(spec["gaitrite_csv"])

        trials.append(
            TrialData(
                trial_id=str(spec["trial_id"]),
                patient_id=str(spec["patient_id"]),
                pace=str(spec["pace"]),
                t_left=t_L,
                t_right=t_R,
                raw_left=P_L,
                raw_right=P_R,
                ground_truth=gt,
            )
        )

    # Pack everything into InsoleDataset and save it to the pickle cache
    dataset = InsoleDataset(
        gx=gx,
        gy=gy,
        width_cm=width_cm,
        length_cm=length_cm,
        sensor_radius_cm=outer_radius_cm,
        active_radius_cm=active_radius_cm,
        dataset_radius_cm=dataset_radius_cm,
        sensor_xy_left=xy_L,
        sensor_xy_right=xy_R,
        outline_cm=outline_cm,
        insole_mask=insole_mask,
        W_left=weights_left,
        W_right=weights_right,
        trials=trials,
    )

    cache_path = Path(cache_path)
    with open(cache_path, "wb") as f:
        pickle.dump(dataset.to_cache_dict(), f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"Cached {len(trials)} {pace} trial(s) across {len({tr.patient_id for tr in trials})} patient(s) "
        f"-> {cache_path} ({cache_path.stat().st_size / 1e6:.2f} MB)"
    )
    return dataset


def load_cached_dataset(cache_path: str | Path = CACHE_PATH) -> InsoleDataset:
    """Load preprocessed Normal Pace dataset from disk (builds cache automatically if missing)."""
    cache_path = Path(cache_path)
    if not cache_path.exists():
        return build_dataset(cache_path=cache_path)
    with open(cache_path, "rb") as f:
        payload = pickle.load(f)
    dataset = InsoleDataset.from_cache_dict(payload)
    if not dataset.trials:
        return build_dataset(cache_path=cache_path)
    return dataset


if __name__ == "__main__":
    ds = build_dataset()
    print(
        f"Insole: w={ds.width_cm:.3f} cm, l={ds.length_cm:.3f} cm | "
        f"target outer r={ds.sensor_radius_cm:.3f} cm (D={20*ds.sensor_radius_cm:.2f} mm), "
        f"active r={ds.active_radius_cm:.3f} cm (D={20*ds.active_radius_cm:.2f} mm) | "
        f"dataset pad r={ds.dataset_radius_cm:.3f} cm (D={20*ds.dataset_radius_cm:.2f} mm)"
    )
    print(
        f"Positioning box bounds: x in [{ds.bounds[0][0]:.3f}, {ds.bounds[0][1]:.3f}] cm, "
        f"y in [{ds.bounds[1][0]:.3f}, {ds.bounds[1][1]:.3f}] cm"
    )
    np_trials = ds.get_trials_by_pace(TARGET_PACE)
    if np_trials:
        raw_base = score_raw_baseline(ds, trials=np_trials)
        print(
            f"Unmodified 32-sensor baseline on {len(np_trials)} {TARGET_PACE} trial(s): "
            f"E={raw_base['E_ms']:.2f} ms "
            f"(HS={raw_base['HS_ms']:.2f}, TO={raw_base['TO_ms']:.2f}, "
            f"Step={raw_base['Step_ms']:.2f}, Stride={raw_base['Stride_ms']:.2f})"
        )
        print(
            "Dataset 32-sensor hardware geometry check:",
            check_constraints(ds.sensor_xy_left, sensor_radius_cm=ds.dataset_radius_cm),
        )