"""Per-window production-sampling entry point for the parallel umbrella/string path.

Run as a SUBPROCESS, one per window, pinned to a scheduler-owned GPU through
``CUDA_VISIBLE_DEVICES`` or ``NVIDIA_VISIBLE_DEVICES``. A fresh process per window is deliberate:
after serial chained initialization the parent holds a live CUDA context, and forking that is unsafe
— a clean subprocess gets its own context on its own GPU.

Contract: load the persisted window string + this window's seed state, build the ML/MM engine, run one
umbrella window (equilibration + production, recording if ``fes.record_stride`` > 0), and write
``<out>/_windows/window_<k>/{samples.npz, rec.nc, rec.npz}``. Exit 0 on success, non-zero on failure so
the parent can detect a dead window instead of silently collecting a hole.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np


def _begin_window_attempt(out: Path, index: int, done_name: str = "done.json") -> tuple[Path, Path]:
    """Invalidate the prior completion marker before seed loading or engine construction can fail."""
    wdir = Path(out) / "_windows" / f"window_{int(index):04d}"
    wdir.mkdir(parents=True, exist_ok=True)
    done_path = wdir / done_name
    done_path.unlink(missing_ok=True)
    return wdir, done_path


def _configure_array_gpu(cfg: dict) -> str:
    """Validate scheduler ownership and pin OpenMM to the sole visible logical device."""
    gpu_ids = cfg["fes"].get("gpu_ids")
    logical_zero_only = gpu_ids is None or [int(x) for x in gpu_ids] == [0]
    if int(cfg["fes"].get("max_workers", 1) or 1) != 1 or not logical_zero_only:
        raise RuntimeError(
            "array window tasks require fes.max_workers=1 and fes.gpu_ids omitted or [0]")
    visible_var = "CUDA_VISIBLE_DEVICES"
    raw_visible = os.environ.get(visible_var, "")
    if not raw_visible.strip():
        visible_var = "NVIDIA_VISIBLE_DEVICES"
        raw_visible = os.environ.get(visible_var, "")
    visible = [x.strip() for x in raw_visible.split(",") if x.strip()]
    if len(visible) != 1:
        raise RuntimeError(
            "array window tasks require exactly one scheduler-provided CUDA_VISIBLE_DEVICES or "
            f"NVIDIA_VISIBLE_DEVICES token; selected {visible_var}={visible!r}")
    os.environ["FESCAPE_OPENMM_DEVICE_INDEX"] = "0"
    return visible[0]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fescape._window")
    ap.add_argument("--config", required=True)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--out", required=True, help="method output dir (d_umbrella / d_swarm)")
    ap.add_argument("--window", type=int, required=True)
    ap.add_argument("--array-task", action="store_true",
                    help="enforce one scheduler-visible GPU and no nested in-node fan-out")
    args = ap.parse_args(argv)

    from .config import load_config
    from .cvsetup import build_cvset
    from .string import String
    from .engines.openmm_nnpmm import OpenMMEngine
    from .recorder import TrajectoryRecorder
    from .fes import run_umbrella, atomic_save_npz, sampling_strides, window_steps_for, window_force_for
    from .fe_core import _write_engine_provenance
    from . import parallel as par

    cfg = load_config(args.config)
    out = Path(args.out)
    expected_fp = par.expected_prep_fingerprints(cfg, Path(args.workdir), out)
    prep = par.load_preparation(out, expected_fingerprint=expected_fp)
    if args.array_task:
        _configure_array_gpu(cfg)
    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    k = int(args.window)

    images = np.load(out / "string_windows.npy")
    string = String(images, periods=cvset.periods)
    if not (0 <= k < len(images)):
        raise SystemExit(f"window {k} out of range for {len(images)} windows")

    # Publish done.json last, and invalidate an older publication before any operation in this attempt
    # can fail. Otherwise an engine-build failure could leave the old samples collectable as if rerun.
    wdir, done_path = _begin_window_attempt(out, k, par.WINDOW_DONE_FILE)
    seed_path = out / "_seeds" / f"state_{k:04d}.npz"
    state = OpenMMEngine.load_state_from(seed_path)

    # Build on the sole scheduler-visible GPU; platform=auto resolves it as logical device zero.
    engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=cfg["reactant"],
                          engine_kw=cfg["engine"])
    engine.build(positions_ang=state[0] * 10.0,
                 box_ang=None if state[1] is None else np.asarray(state[1]) * 10.0)
    engine.load_state(state)                       # exact seed positions + box for THIS window
    _write_engine_provenance(engine, wdir)
    print(f"[window {k}] platform={engine.platform_name} "
          f"openmm_device={os.environ.get('FESCAPE_OPENMM_DEVICE_INDEX', 'default')} "
          f"cuda_visible={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')} "
          f"nvidia_visible={os.environ.get('NVIDIA_VISIBLE_DEVICES', 'default')}", flush=True)

    wf = cfg["fes"]["window_force"]
    force_constants = window_force_for(cfg["fes"], k, len(cvset))
    rec_stride = int(cfg["fes"].get("record_stride", 0) or 0)
    recorder = None
    if rec_stride > 0:
        n_atoms = int(np.asarray(engine.get_positions()).shape[0])
        dt_ps = float(cfg["engine"].get("timestep_fs", 1.0)) / 1000.0
        recorder = TrajectoryRecorder(wdir, n_atoms=n_atoms, dt_ps=dt_ps, prefix="rec")

    rec_summary = None
    try:
        samples = run_umbrella(engine, cvset, string, k=wf, fes_kw=cfg["fes"],
                               init_states=None, recorder=recorder, windows=[k])
    finally:
        try:
            rec_summary = recorder.close() if recorder else None
        finally:
            engine.close()

    atomic_save_npz(wdir / "samples.npz", samples=np.asarray(samples[k], float),
                    window=np.asarray(k), center=np.asarray(string.images[k], float),
                    generation=np.asarray(prep["generation"]), force_constants=force_constants)
    n_steps = window_steps_for(cfg["fes"], k)
    sample_stride, record_stride, energy_stride = sampling_strides(cfg["fes"], n_steps,
                                                                   recorder is not None)
    par._atomic_write_json(done_path, {
        "generation": prep["generation"],
        "index": k,
        "center": np.asarray(string.images[k], float).tolist(),
        "force_constants": force_constants.tolist(),
        "requested_steps": n_steps,
        "completed_steps": n_steps,
        "sampling_fingerprint": par.window_sampling_fingerprint(cfg["fes"], k),
        "n_samples": int(len(samples[k])),
        "n_cv": int(np.asarray(samples[k]).shape[1]),
        "sample_stride": sample_stride,
        "record_stride": record_stride,
        "energy_stride": energy_stride,
        "n_frames": int(rec_summary.get("n_frames", 0) if rec_summary else 0),
        "n_energy": int(rec_summary.get("n_energy", 0) if rec_summary else 0),
    })
    print(f"[window {k}] done nsamp={len(samples[k])} -> {wdir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
