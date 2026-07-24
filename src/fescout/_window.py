"""Per-window production-sampling entry point for the parallel umbrella/string path.

Run as a SUBPROCESS, one per window, pinned to a single GPU via ``CUDA_VISIBLE_DEVICES`` set by the
parent (see ``fescout.parallel``). A fresh process per window is deliberate: after the serial chained
initialization the parent holds a live CUDA context, and forking that is unsafe — a clean subprocess
gets its own context on its own GPU.

Contract: load the persisted window string + this window's seed state, build the ML/MM engine, run one
umbrella window (equilibration + production, recording if ``fes.record_stride`` > 0), and write
``<out>/_windows/window_<k>/{samples.npz, rec.nc, rec.npz}``. Exit 0 on success, non-zero on failure so
the parent can detect a dead window instead of silently collecting a hole.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fescout._window")
    ap.add_argument("--config", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True, help="method output dir (d_umbrella / d_swarm)")
    ap.add_argument("--window", type=int, required=True)
    args = ap.parse_args(argv)

    from .config import load_config
    from .cvsetup import build_cvset
    from .string import String
    from .engines.openmm_nnpmm import OpenMMEngine
    from .recorder import TrajectoryRecorder
    from .fes import run_umbrella, atomic_save_npz

    cfg = load_config(args.config)
    out = Path(args.out)
    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    k = int(args.window)

    images = np.load(out / "string_windows.npy")
    string = String(images, periods=cvset.periods)
    if not (0 <= k < len(images)):
        raise SystemExit(f"window {k} out of range for {len(images)} windows")

    seed_path = out / "_seeds" / f"state_{k:04d}.npz"
    state = OpenMMEngine.load_state_from(seed_path)

    # Build on whatever GPU the parent pinned via CUDA_VISIBLE_DEVICES; platform=auto -> that device.
    engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=cfg["reactant"],
                          engine_kw=cfg["engine"])
    engine.build(positions_ang=state[0] * 10.0)   # nm -> Angstrom for the build's reference geometry
    engine.load_state(state)                       # exact seed positions + box for THIS window

    wdir = out / "_windows" / f"window_{k:04d}"
    wdir.mkdir(parents=True, exist_ok=True)
    wf = float(cfg["fes"]["window_force"])
    rec_stride = int(cfg["fes"].get("record_stride", 0) or 0)
    recorder = None
    if rec_stride > 0:
        n_atoms = int(np.asarray(engine.get_positions()).shape[0])
        dt_ps = float(cfg["engine"].get("timestep_fs", 1.0)) / 1000.0
        recorder = TrajectoryRecorder(wdir, n_atoms=n_atoms, dt_ps=dt_ps, prefix="rec")

    try:
        samples = run_umbrella(engine, cvset, string, k=wf, fes_kw=cfg["fes"],
                               init_states=None, recorder=recorder, windows=[k])
    finally:
        rec_summary = recorder.close() if recorder else None

    atomic_save_npz(wdir / "samples.npz", samples=np.asarray(samples[k], float),
                    window=np.asarray(k), center=np.asarray(string.images[k], float))
    if rec_summary:
        # record where the recording landed so the parent can concatenate in window order
        atomic_save_npz(wdir / "rec_meta.npz",
                        nc=np.asarray(rec_summary.get("nc") or "", dtype=object),
                        npz=np.asarray(rec_summary.get("npz") or "", dtype=object),
                        n_frames=np.asarray(int(rec_summary.get("n_frames", 0))))
    print(f"[window {k}] done nsamp={len(samples[k])} -> {wdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
