"""Per-window parallelism for umbrella / string production sampling.

MM prep and the chained window initialization are inherently serial (window i is seeded from window i-1),
so they run once in the parent on one GPU. Production sampling of each window is then independent, and this
module fans those windows out over the node's GPUs as subprocesses (``fescout._window``), one per GPU at a
time, up to ``fes.max_workers``. A subprocess per window — not threads or fork — because the parent already
holds a live CUDA context after the chained init and forking it is unsafe.

Across NODES, use the scheduler array path instead (``run_umbrella(windows=..., window_dir=...)`` +
``collect_window_samples``, one array task per window subset); this module is the single-job, intra-node
multi-GPU driver.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Optional

import numpy as np


def detect_gpu_ids(explicit: Optional[List[int]] = None,
                   max_per_node: Optional[int] = None) -> List[int]:
    """GPU ids this job may use. Explicit `gpu_ids` wins; else CUDA_VISIBLE_DEVICES; else nvidia-smi count;
    else [0]. Truncated to `max_per_node` when given."""
    ids: List[int]
    if explicit:
        ids = [int(g) for g in explicit]
    else:
        cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if cvd:
            ids = [int(x) for x in cvd.split(",") if x != ""]
        else:
            ids = []
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                                     capture_output=True, text=True, timeout=30)
                ids = [int(x) for x in out.stdout.split() if x.strip().isdigit()]
            except (OSError, subprocess.SubprocessError, ValueError):
                ids = []            # no nvidia-smi (CPU box / test) -> fall through to [0]
            if not ids:
                ids = [0]
    if max_per_node is not None and max_per_node > 0:
        ids = ids[:max_per_node]
    return ids


def resolve_workers(cfg: dict, n_windows: int, logger=print) -> tuple:
    """(max_workers, gpu_ids) actually used. Clamped to the number of windows and the GPUs available."""
    fes = cfg["fes"]
    gpu_ids = detect_gpu_ids(fes.get("gpu_ids"), fes.get("max_workers_per_node"))
    requested = int(fes.get("max_workers", 1) or 1)
    workers = max(1, min(requested, n_windows, len(gpu_ids)))
    if requested > workers:
        logger(f"[parallel] max_workers {requested} clamped to {workers} "
               f"(windows={n_windows}, gpus={len(gpu_ids)}={gpu_ids})")
    return workers, gpu_ids


def persist_prep(out: Path, string, image_states, engine, logger=print) -> None:
    """Write the window string + each window's seed state so subprocess windows share one initialization."""
    out = Path(out)
    np.save(out / "string_windows.npy", np.asarray(string.images, float))
    seeds = out / "_seeds"
    seeds.mkdir(parents=True, exist_ok=True)
    for i, st in enumerate(image_states):
        engine.save_state_to(st, seeds / f"state_{i:04d}.npz")
    logger(f"[parallel] persisted {len(image_states)} window seed states -> {seeds}")


def run_windows_parallel(config_path: str, out: Path, n_windows: int, cfg: dict, logger=print) -> None:
    """Launch one subprocess per window, at most `max_workers` at a time, round-robin over GPUs.

    Raises RuntimeError listing any window whose subprocess exited non-zero — a dead window must not be
    silently collected as a hole (that reads the largest sampled shoulder as the barrier)."""
    out = Path(out)
    workers, gpu_ids = resolve_workers(cfg, n_windows, logger=logger)
    logger(f"[parallel] {n_windows} windows over {workers} worker(s) on GPU(s) {gpu_ids}")

    pending = list(range(n_windows))
    running: dict = {}          # popen -> (window, gpu)
    free_gpus = list(gpu_ids[:workers])
    failed: List[int] = []
    logdir = out / "_windows"
    logdir.mkdir(parents=True, exist_ok=True)

    def launch(win: int, gpu: int):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONUNBUFFERED"] = "1"
        lf = open(logdir / f"window_{win:04d}.log", "w")
        cmd = [sys.executable, "-m", "fescout._window", "--config", config_path,
               "--workdir", str(out.parent), "--out", str(out), "--window", str(win)]
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        p._logfile = lf  # type: ignore[attr-defined]
        running[p] = (win, gpu)
        logger(f"[parallel] launched window {win} on GPU {gpu} (pid {p.pid})")

    while pending or running:
        while pending and free_gpus:
            launch(pending.pop(0), free_gpus.pop(0))
        time.sleep(5)
        for p in list(running):
            rc = p.poll()
            if rc is None:
                continue
            win, gpu = running.pop(p)
            lf = getattr(p, "_logfile", None)
            if lf is not None:
                lf.close()          # flush this window's captured stdout/stderr to disk
            free_gpus.append(gpu)
            if rc != 0:
                failed.append(win)
                logger(f"[parallel] window {win} FAILED (rc={rc}); see {logdir}/window_{win:04d}.log")
            else:
                logger(f"[parallel] window {win} finished (GPU {gpu} freed)")

    if failed:
        raise RuntimeError(
            f"{len(failed)} umbrella window(s) failed: {sorted(failed)}. Re-run those windows "
            f"(logs in {logdir}/window_*.log) before collecting; a missing window makes the barrier "
            "meaningless.")


def collect_parallel(out: Path, n_windows: int, label: str, topology: str, record: bool,
                     logger=print) -> tuple:
    """Gather per-window subprocess output: the MBAR sample list, and (if recorded) one concatenated
    recording matching the serial TrajectoryRecorder output shape. Returns (samples, rec_summary)."""
    out = Path(out)
    samples: List[np.ndarray] = []
    missing = []
    for i in range(n_windows):
        f = out / "_windows" / f"window_{i:04d}" / "samples.npz"
        if not f.exists():
            missing.append(i)
            continue
        samples.append(np.asarray(np.load(f, allow_pickle=True)["samples"], float))
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {n_windows} windows produced no samples ({missing[:12]}"
            f"{'...' if len(missing) > 12 else ''}); cannot collect a PMF with a hole.")

    rec_summary = None
    if record:
        rec_summary = _concat_recordings(out, n_windows, label, topology, logger=logger)
    return samples, rec_summary


def _concat_recordings(out: Path, n_windows: int, label: str, topology: str, logger=print) -> dict:
    """Concatenate per-window rec.nc / rec.npz (in window order) into <label>.nc / <label>.npz, matching
    what the serial TrajectoryRecorder writes, so TS extraction and committor selection work unchanged."""
    from parmed.amber import NetCDFTraj

    out = Path(out)
    nc_out = out / f"{label}.nc"
    npz_out = out / f"{label}.npz"
    _n_atoms = [None]   # topology is loaded lazily, only if some window actually recorded coordinates

    def n_atoms():
        if _n_atoms[0] is None:
            from parmed import load_file
            _n_atoms[0] = len(load_file(topology).atoms)
        return _n_atoms[0]

    traj = None
    energy: List[float] = []
    cv: List[np.ndarray] = []
    window: List[int] = []
    n_frames = 0
    for i in range(n_windows):
        wdir = out / "_windows" / f"window_{i:04d}"
        rec_npz = wdir / "rec.npz"
        rec_nc = wdir / "rec.nc"
        if not rec_npz.exists():
            continue
        d = np.load(rec_npz)
        energy.extend(np.asarray(d["energy"], float).tolist())
        cv.extend(list(np.asarray(d["cv"], float)))
        window.extend(np.asarray(d["window"], int).tolist())
        if rec_nc.exists():
            src = NetCDFTraj.open_old(str(rec_nc))
            coords = np.asarray(src.coordinates)          # (frames, n_atoms, 3)
            boxes = np.asarray(src.box) if src.hasbox else None
            if traj is None:
                traj = NetCDFTraj.open_new(str(nc_out), n_atoms(), box=boxes is not None)
            for fi in range(coords.shape[0]):
                traj.add_coordinates(coords[fi])
                if boxes is not None:
                    traj.add_box(boxes[fi])
            n_frames += coords.shape[0]
            src.close()
    if traj is not None:
        traj.close()
    np.savez(npz_out, energy=np.asarray(energy, float),
             cv=np.asarray(cv, float) if cv else np.zeros((0, 0)),
             window=np.asarray(window, int))
    logger(f"[parallel] concatenated {n_frames} recorded frames -> {nc_out.name}")
    return {"nc": str(nc_out) if traj is not None else None, "npz": str(npz_out), "n_frames": n_frames}
