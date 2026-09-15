"""Extract transition-state candidates from a recorded production run at projected PMF maxima.

Given the recorded trajectory (energy/CV in the .npz, coordinates in the .nc) and the MBAR PMF, project
every recorded frame onto the path coordinate s, find the PMF barrier(s), and write the recorded frame
closest to each barrier as an MD-ready ``ts.rst7`` (or ``ts_1.rst7``, ``ts_2.rst7`` … for a multi-step
reaction). These structures seed committor analysis. A projected PMF maximum, or alignment of a path
with a free-energy gradient, does not establish a multidimensional saddle or a dynamical TSE.

Two ways to split a multi-step PMF into per-step barriers:
  * ``umbrella`` supplies ``segment_bounds`` (the explicit CV-space segments the user defined) — each
    segment yields one barrier/TS.
  * ``string`` optimizes the path freely, so the images no longer map to input segments; instead the
    barriers are found as the local maxima of the PMF (prominence-filtered).
In both cases each barrier's activation is measured from ITS OWN reactant-side basin (for a step-2
barrier that is the intermediate, not the overall reactant), and each TS records the ``barrier_s`` it
sits at so the committor stage shoots that TS's barrier — not the global one.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import List, Optional

import numpy as np

from .render import atomic_write_text

_EPS = 1e-9
TS_META = "ts_meta.json"


def frame_s(rec_summary: dict, fes_result: dict, string, cvset) -> np.ndarray:
    """Path coordinate s in [0,1] for every recorded frame (uses the PMF's path-CV lambda)."""
    from fescout.fes import path_cv, auto_lambda
    cv = np.load(rec_summary["npz"])["cv"]                      # (n_frames, nCV)
    lam = fes_result.get("lambda") or auto_lambda(string)
    s_frames, _ = path_cv(cv, string.images, lam, cvset)
    return np.asarray(s_frames, float)


def _reactant_side_basin(F: np.ndarray, s_grid: np.ndarray, region_mask: np.ndarray,
                         s_peak: float) -> float:
    """Lowest PMF value on the reactant side (s <= s_peak) of a barrier's region.

    The forward activation barrier is referenced to this basin — for a step-2 barrier that is the
    intermediate, NOT the overall reactant/global minimum (which may be the lower product basin)."""
    left = region_mask & (s_grid <= s_peak + _EPS)
    Fleft = np.where(left, F, np.nan)
    if np.all(np.isnan(Fleft)):                                # peak at the very start of the region
        Fleft = np.where(region_mask, F, np.nan)
    return float(np.nanmin(Fleft))


def _segment_barriers(F: np.ndarray, s_grid: np.ndarray, s_labels: np.ndarray,
                      bounds: List[int]) -> List[dict]:
    """One barrier per user CV-segment. ``bounds[i]`` = index one past segment i's last image; the
    shared intermediate is the previous segment's LAST image (index ``bounds[i-1] - 1``), so segment i
    spans image indices ``[bounds[i-1]-1, bounds[i]-1]`` — contiguous, with no gap between segments.

    ``s_labels`` are the images' NORMALIZED CUMULATIVE ARC-LENGTH positions — the SAME labels ``path_cv``
    assigns — so the segment's s-bounds match the PMF coordinate. Using image-index fractions here would
    misplace the boundary whenever window density differs between segments (a short segment with many
    windows would steal part of the next segment)."""
    multi_image = len(s_labels) > 1
    seg_starts = [0] + [b - 1 for b in bounds[:-1]]
    barriers: List[dict] = []
    for i0, i1 in zip(seg_starts, bounds):
        s_lo = float(s_labels[i0]) if multi_image else 0.0
        s_hi = float(s_labels[i1 - 1]) if multi_image else 1.0
        in_seg = (s_grid >= s_lo - _EPS) & (s_grid <= s_hi + _EPS)
        Fseg = np.where(in_seg, F, np.nan)
        if np.all(np.isnan(Fseg)):
            continue
        s_peak = float(s_grid[np.nanargmax(Fseg)])
        f_peak = float(np.nanmax(Fseg))
        f_basin = _reactant_side_basin(F, s_grid, in_seg, s_peak)
        region = np.flatnonzero(in_seg & np.isfinite(F))
        location = "boundary" if s_peak in (s_grid[region[0]], s_grid[region[-1]]) else "interior"
        barriers.append({"s_peak": s_peak, "barrier_kcal": f_peak - f_basin,
                         "pmf_maximum_location": location})
    return barriers


def _peak_barriers(F: np.ndarray, s_grid: np.ndarray, prominence: Optional[float] = None) -> List[dict]:
    """Barriers as prominence-filtered local maxima of the PMF (for a freely optimized `string` path).

    Empty PMF bins (NaN) are dropped to a contiguous finite sub-grid before peak finding; the barrier's
    reactant-side basin is the peak's left base (scipy topographic prominence)."""
    from scipy.signal import find_peaks

    finite = np.isfinite(F)
    if not finite.any():
        return []
    idx = np.where(finite)[0]
    Ff = F[idx]
    sf = s_grid[idx]
    span = float(np.nanmax(Ff) - np.nanmin(Ff))
    if prominence is None:
        prominence = max(0.5, 0.15 * span)                     # kcal/mol; ignore tiny MBAR ripples
    peaks, _ = find_peaks(Ff, prominence=prominence)
    if peaks.size == 0:
        peaks = np.array([int(np.argmax(Ff))])                 # monotonic / single boundary maximum
    # Each barrier is referenced to the basin IMMEDIATELY preceding it (the valley since the previous
    # peak, or the reactant well for the first) — NOT scipy's topographic left base, which for the
    # highest peak reaches all the way back to the global minimum and over-counts a later step.
    out: List[dict] = []
    prev = 0
    for p in peaks:
        basin = float(np.min(Ff[prev:p + 1]))
        out.append({"s_peak": float(sf[p]), "barrier_kcal": float(Ff[p]) - basin,
                    "pmf_maximum_location": "boundary" if p in (0, len(Ff) - 1) else "interior"})
        prev = int(p)
    return out


def _read_frames(nc_path, indices: List[int]):
    """Read ONLY the requested frames' coordinates (+ box) from an AMBER NetCDF trajectory, without
    materializing the whole (n_frames, n_atoms, 3) array in RAM. Returns (coords[len(idx)], boxes|None).

    Uses scipy's memory-mapped NetCDF-3 reader (AMBER trajectories are classic NetCDF-3), so a large
    recording of a big solvated box no longer risks OOM at TS extraction — only a handful of frames load."""
    import warnings
    from scipy.io import netcdf_file
    f = netcdf_file(str(nc_path), "r", mmap=True)
    try:
        cvar = f.variables["coordinates"]
        coords = np.array([np.array(cvar[i], dtype=float) for i in indices])  # copies just these frames
        boxes = None
        if "cell_lengths" in f.variables and "cell_angles" in f.variables:
            cl, ca = f.variables["cell_lengths"], f.variables["cell_angles"]
            boxes = np.array([[*np.array(cl[i], float), *np.array(ca[i], float)] for i in indices])
            del cl, ca
        del cvar
        return coords, boxes
    finally:
        # data is already copied out; silence scipy's conservative "arrays still referring to mmap" warning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f.close()


def _clear_old_ts(out: Path) -> None:
    """Remove any TS files from a previous run so a single->multi (or multi->single) rerun cannot leave
    a stale ``ts.rst7`` that masks the newly written ``ts_*.rst7`` (and vice versa)."""
    for p in [out / "ts.rst7", out / TS_META, *out.glob("ts_*.rst7")]:
        if p.exists():
            p.unlink()


def select_shooting_points(method_dir, prefix: str, cvset, n_points: int,
                           barrier_s: Optional[float] = None, tol: float = 0.05,
                           *, reweight: bool = False, seed: int = 90001) -> List[dict]:
    """Recorded frames near a barrier, with coordinates AND each frame's periodic cell in Angstrom.

    ``barrier_s`` picks WHICH barrier to shoot (a multi-step run has several); when None it falls back to
    the global PMF maximum. Reads the method's recording (``<prefix>.nc`` + ``.npz``), projects every
    recorded frame onto s, and returns up to ``n_points`` frames within ``tol`` of ``barrier_s`` (falling
    back to the closest frames if none are within tol). Returns dictionaries with ``positions_ang``,
    ``box_ang`` (3x3 row vectors, or None for a nonperiodic recording), and selection provenance.
    The selected configurations are not assumed statistically independent.
    """
    from fescout.fes import path_cv, auto_lambda
    from fescout.string import String

    md = Path(method_dir)
    if reweight:
        return _weighted_shooting_points(md, prefix, cvset, n_points, barrier_s, tol, seed)
    nc = md / f"{prefix}.nc"
    if not nc.exists():
        return []
    fes = np.load(md / "fes.npz")
    if barrier_s is None:
        barrier_s = float(fes["s"][np.nanargmax(fes["F_s"])])
    string = String(np.load(md / "string_final.npy"), periods=cvset.periods)
    cv = np.load(md / f"{prefix}.npz")["cv"]
    # reuse the lambda the PMF was built with (persisted to fes.npz); fall back to auto only if absent
    lam = float(fes["lambda"]) if "lambda" in fes.files else auto_lambda(string)
    s_frames, _ = path_cv(cv, string.images, lam, cvset)
    dist = np.abs(np.asarray(s_frames) - barrier_s)
    near = np.where(dist <= tol)[0]
    if near.size == 0:
        near = np.argsort(dist)[:n_points]
    pick = [int(i) for i in near[np.linspace(0, near.size - 1, min(n_points, near.size)).astype(int)]]
    frames, boxes = _read_frames(nc, pick)                    # read only the selected frames
    return [{"positions_ang": frames[i], "box_ang": _box_vectors(boxes[i]) if boxes is not None else None,
             "frame": idx, "s_frame": float(s_frames[idx]), "barrier_s": float(barrier_s)}
            for i, idx in enumerate(pick)]


def _weighted_shooting_points(md, prefix, cvset, n_points, barrier_s, tol, seed):
    """Uniformly select recorded, decorrelated frames and retain their MBAR importance weights.

    The MBAR solve uses the coordinate recording's OWN CV rows. Its sampling frequency may differ
    from the PMF's CV series. Uniform sampling without replacement preserves the relative importance
    weights; drawing according to those weights and weighting again would apply the bias twice.
    """
    from .fes import path_cv, reweight_umbrella_samples

    required = [md / f"{prefix}.nc", md / f"{prefix}.npz", md / "fes.npz", md / "string_final.npy"]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise ValueError("ensemble committor needs stationary window recordings; missing "
                         f"{missing}. Run umbrella/string with fes.record_stride > 0, or explicitly "
                         "set n_shot_points: 1 to test only the candidate structure.")
    with np.load(md / "fes.npz") as saved:
        for key in ("window_force_constants", "kT", "lambda"):
            if key not in saved:
                raise ValueError(f"fes.npz lacks {key}; recollect the FES with the sampling parameters "
                                 "that produced these windows before ensemble committor analysis")
        centers = np.load(md / "string_final.npy")
        forces = np.array(saved["window_force_constants"], float)
        if forces.shape != (len(centers), len(cvset)):
            raise ValueError("saved window force table must provide every window and CV")
        kT, lam = float(saved["kT"]), float(saved["lambda"])
        if barrier_s is None:
            barrier_s = float(saved["s"][np.nanargmax(saved["F_s"])])
    if n_points < 1 or not np.isfinite(tol) or not 0 < tol <= 1 or not np.isfinite(barrier_s):
        raise ValueError("invalid number of shooting points or TS region")
    with np.load(md / f"{prefix}.npz") as record:
        if not all(key in record for key in ("cv", "window", "step")):
            raise ValueError("recorded frames need cv, window and step provenance for reweighting")
        cv, windows, steps = [np.array(record[k]) for k in ("cv", "window", "step")]
    if cv.ndim != 2 or windows.shape != (len(cv),) or steps.shape != (len(cv),):
        raise ValueError("coordinate-recording CV/window/step lengths do not match")
    if np.any(windows != windows.astype(int)) or np.any((windows < 0) | (windows >= len(centers))):
        raise ValueError("recording contains invalid source-window indices")
    groups = [np.flatnonzero(windows == i) for i in range(len(centers))]
    if any(len(idx) == 0 for idx in groups):
        raise ValueError("all umbrella windows need coordinate recordings for ensemble reweighting")
    if any(np.any(np.diff(steps[idx]) <= 0) for idx in groups):
        raise ValueError("recorded steps must increase within each stationary window")
    from .fes import KB_KCAL
    info = reweight_umbrella_samples(
        [cv[idx] for idx in groups], centers, 1.0, cvset,
        fes_kw={"temperature_K": kT / KB_KCAL, "decorrelate": True,
                "window_force_by_index": {i: force.tolist() for i, force in enumerate(forces)}})
    mapping = np.array([groups[int(w)][int(i)] for w, i in
                        zip(info["sample_windows"], info["sample_indices"])], int)
    s, _ = path_cv(info["cv"], centers, lam, cvset)
    eligible = np.flatnonzero((np.abs(s - barrier_s) <= tol) & (info["weights"] > 0))
    if not len(eligible):
        raise ValueError("no decorrelated recorded configurations in the requested TS region; "
                         "extend nearby stationary windows or review committor.selection_width")
    pool_weights = info["weights"][eligible]
    pool_weights = pool_weights / pool_weights.sum()
    rng = np.random.default_rng(seed)
    pick = np.sort(rng.choice(eligible, size=min(n_points, len(eligible)), replace=False))
    weights = info["weights"][pick]
    weights = weights / weights.sum()
    frame_indices = mapping[pick]
    frames, boxes = _read_frames(md / f"{prefix}.nc", frame_indices.tolist())
    return [{"positions_ang": frames[j], "box_ang": _box_vectors(boxes[j]) if boxes is not None else None,
             "frame": int(idx), "window": int(windows[idx]), "step": int(steps[idx]),
             "weight": float(weights[j]), "s_frame": float(s[pick[j]]),
             "barrier_s": float(barrier_s), "selection_width": float(tol),
             "pool_size": int(len(eligible)), "pool_effective_samples": float(1 / np.sum(pool_weights**2)),
             "selection_method": "uniform_subset_of_decorrelated_recordings_with_mbar_weights",
             "sampling_kT": kT}
            for j, idx in enumerate(frame_indices)]


def _box_vectors(box6: np.ndarray) -> np.ndarray:
    """AMBER cell lengths/angles (Angstrom/degrees) to canonical triclinic row vectors."""
    from parmed.geometry import box_lengths_and_angles_to_vectors

    cell = np.asarray(box6, float)
    if cell.shape != (6,) or not np.all(np.isfinite(cell)) or np.any(cell[:3] <= 0):
        raise ValueError("recorded shooting frame has invalid periodic cell lengths/angles")
    if np.any(cell[3:] <= 0) or np.any(cell[3:] >= 180):
        raise ValueError("recorded shooting frame has invalid periodic cell angles")
    from parmed import unit
    vectors = box_lengths_and_angles_to_vectors(*cell)
    box = np.asarray(vectors.value_in_unit(unit.angstrom), float)
    if not np.all(np.isfinite(box)) or np.linalg.det(box) <= 0:
        raise ValueError("recorded shooting frame has a degenerate periodic cell")
    return box


def extract_ts(rec_summary: dict, fes_result: dict, string, cvset, topology: str, outdir,
               segment_bounds: Optional[List[int]] = None, logger=print) -> List[dict]:
    """Write candidate structures at projected PMF maxima. Returns one dict per candidate.

    ``segment_bounds`` (umbrella) splits the PMF by the user's CV-segments; without it (string) the
    barriers are the PMF's prominence-filtered local maxima. Each TS records its own ``barrier_s``."""
    import parmed

    out = Path(outdir)
    # Clear any prior run's TS files FIRST — even if this rerun extracts nothing (record_stride=0 or no
    # barrier), the committor must not silently validate a stale TS from an earlier generation.
    _clear_old_ts(out)

    if not rec_summary or not rec_summary.get("nc"):
        logger("[ts] no recorded trajectory (record_stride=0?); cannot extract a TS candidate")
        return []

    s_frames = frame_s(rec_summary, fes_result, string, cvset)
    F = np.asarray(fes_result["F_s"], float)
    s_grid = np.asarray(fes_result["s"], float)

    # `umbrella` always supplies segment_bounds (the user's declared CV-segments) — honor them, so a
    # single-segment "concerted" run yields ONE TS (its global barrier) and an N-segment run yields N.
    # `string` optimizes the path freely (bounds=None), so its barriers are the PMF's local maxima.
    if segment_bounds is not None:
        from .fes import arc_labels
        barriers = _segment_barriers(F, s_grid, arc_labels(string.images, cvset), list(segment_bounds))
    else:
        barriers = _peak_barriers(F, s_grid)
    if not barriers:
        logger("[ts] no PMF barrier found; no TS candidate extracted")
        return []

    # frame index nearest each barrier's s, then read ONLY those frames from disk (not the whole traj)
    picks = [int(np.argmin(np.abs(s_frames - bar["s_peak"]))) for bar in barriers]
    coords, boxes = _read_frames(rec_summary["nc"], picks)

    multi = len(barriers) > 1
    results: List[dict] = []
    meta: dict = {}
    for si, bar in enumerate(barriers):
        star = bar["s_peak"]
        idx = picks[si]
        st = parmed.load_file(topology)
        st.coordinates = coords[si]
        if boxes is not None:
            st.box = boxes[si]
        elif st.box is not None:
            raise ValueError("periodic TS candidate frame has no recorded box; refusing to substitute "
                             "the topology's cell for the sampled cell")
        name = f"ts_{si + 1}.rst7" if multi else "ts.rst7"
        path = out / name
        tmp = str(path) + ".tmp"
        st.save(tmp, format="rst7", overwrite=True)            # atomic write
        os.replace(tmp, path)
        candidate = {"frame": idx, "s_frame": float(s_frames[idx]),
                     "barrier_s": star, "barrier_kcal": float(bar["barrier_kcal"]), "segment": si + 1,
                     "candidate_kind": "projected_pmf_maximum", "scientific_status": "candidate",
                     "pmf_maximum_location": bar["pmf_maximum_location"],
                     "multidimensional_saddle_validated": False, "dynamical_tse_validated": False,
                     "box_source": "recorded_frame" if boxes is not None else "nonperiodic"}
        rec = {"ts": str(path), **candidate}
        results.append(rec)
        meta[name] = candidate
        logger(f"[ts] projected PMF candidate {si + 1}: s={star:.3f} ({bar['barrier_kcal']:.2f} kcal/mol) -> "
               f"frame {idx} (s={s_frames[idx]:.3f}) -> {path}")
    atomic_write_text(out / TS_META, json.dumps(meta, indent=2))
    return results


def load_ts_meta(method_dir, logger=print) -> dict:
    """Per-TS metadata written by ``extract_ts`` ({filename: {barrier_s, barrier_kcal, segment}}); {} if
    absent (e.g. an older run) — callers then fall back to the global barrier. A CORRUPT metadata file is
    NOT swallowed silently (that would downgrade multi-step shooting to the global barrier without notice):
    it is logged so the fallback is visible."""
    p = Path(method_dir) / TS_META
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger(f"[ts] WARNING: unreadable {p} ({exc}); falling back to the global barrier for shooting")
        return {}
