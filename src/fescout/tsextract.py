"""Extract the transition-state structure(s) from a recorded production run at the PMF barrier.

Given the recorded trajectory (energy/CV in the .npz, coordinates in the .nc) and the MBAR PMF, project
every recorded frame onto the path coordinate s, find the PMF maximum (per segment for a multi-step
reaction), and write the recorded frame closest to that barrier as an MD-ready ``ts.rst7`` (or
``ts_1.rst7``, ``ts_2.rst7`` … for multi-step). These structures seed the committor analysis.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import numpy as np


def frame_s(rec_summary: dict, fes_result: dict, string, cvset) -> np.ndarray:
    """Path coordinate s in [0,1] for every recorded frame (uses the PMF's path-CV lambda)."""
    from swarmfes.fes import path_cv, auto_lambda
    cv = np.load(rec_summary["npz"])["cv"]                      # (n_frames, nCV)
    lam = fes_result.get("lambda") or auto_lambda(string)
    s_frames, _ = path_cv(cv, string.images, lam, cvset)
    return np.asarray(s_frames, float)


def select_shooting_points(method_dir, prefix: str, cvset, n_points: int,
                           tol: float = 0.05) -> List[np.ndarray]:
    """Recorded frames near the PMF barrier, as committor shooting points (coords (n_atoms,3), Angstrom).

    Reads the method's recording (``<prefix>.nc`` + ``.npz``), its saved string and PMF, projects every
    recorded frame onto s, and returns up to ``n_points`` frames within ``tol`` of the barrier s (falling
    back to the closest frames if none are within tol)."""
    from parmed.amber import NetCDFTraj
    from swarmfes.fes import path_cv, auto_lambda
    from swarmfes.string import String

    md = Path(method_dir)
    nc = md / f"{prefix}.nc"
    if not nc.exists():
        return []
    fes = np.load(md / "fes.npz")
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
    pick = near[np.linspace(0, near.size - 1, min(n_points, near.size)).astype(int)]
    traj = NetCDFTraj.open_old(str(nc))
    coords = np.asarray(traj.coordinates)
    traj.close()
    return [coords[i] for i in pick]


def extract_ts(rec_summary: dict, fes_result: dict, string, cvset, topology: str, outdir,
               segment_bounds: Optional[List[int]] = None, logger=print) -> List[dict]:
    """Write the TS structure(s) at the PMF barrier(s). Returns one dict per TS."""
    import parmed
    from parmed.amber import NetCDFTraj

    if not rec_summary or not rec_summary.get("nc"):
        logger("[ts] no recorded trajectory (record_stride=0?); cannot extract a TS structure")
        return []

    s_frames = frame_s(rec_summary, fes_result, string, cvset)
    F = np.asarray(fes_result["F_s"], float)
    s_grid = np.asarray(fes_result["s"], float)
    M = len(string.images)
    bounds = list(segment_bounds) if segment_bounds else [M]
    seg_starts = [0] + bounds[:-1]

    traj = NetCDFTraj.open_old(rec_summary["nc"])
    coords = np.asarray(traj.coordinates)                      # (n_frames, n_atoms, 3)
    boxes = np.asarray(traj.box) if traj.box is not None else None
    traj.close()

    out = Path(outdir)
    results: List[dict] = []
    multi = len(bounds) > 1
    for si, (i0, i1) in enumerate(zip(seg_starts, bounds)):
        s_lo = i0 / (M - 1) if M > 1 else 0.0
        s_hi = (i1 - 1) / (M - 1) if M > 1 else 1.0
        in_seg = (s_grid >= s_lo - 1e-9) & (s_grid <= s_hi + 1e-9)
        Fseg = np.where(in_seg, F, np.nan)
        if np.all(np.isnan(Fseg)):
            continue
        star = float(s_grid[np.nanargmax(Fseg)])
        idx = int(np.argmin(np.abs(s_frames - star)))
        st = parmed.load_file(topology)
        st.coordinates = coords[idx]
        if boxes is not None:
            st.box = boxes[idx]
        name = f"ts_{si + 1}.rst7" if multi else "ts.rst7"
        path = out / name
        st.save(str(path), overwrite=True)
        # per-segment activation: measure from THIS segment's basin (not the global PMF minimum), so a
        # multi-step step-2 barrier is referenced to the intermediate, not the overall reactant.
        barrier = float(np.nanmax(Fseg) - np.nanmin(Fseg))
        results.append({"ts": str(path), "frame": idx, "s_frame": float(s_frames[idx]),
                        "barrier_s": star, "barrier_kcal": barrier, "segment": si + 1})
        logger(f"[ts] segment {si + 1}: barrier at s={star:.3f} ({barrier:.2f} kcal/mol) -> "
               f"frame {idx} (s={s_frames[idx]:.3f}) -> {path}")
    return results
