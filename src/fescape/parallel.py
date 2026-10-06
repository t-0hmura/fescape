"""Per-window parallelism for umbrella / string production sampling.

MM prep and the chained window initialization are inherently serial (window i is seeded from window i-1),
so they run once in the parent on one GPU. Production sampling of each window is then independent, and this
module fans those windows out over the node's GPUs as subprocesses (``fescape._window``), one per GPU at a
time, up to ``fes.max_workers``. A subprocess per window — not threads or fork — because the parent already
holds a live CUDA context after the chained init and forking it is unsafe.

Across NODES, use the scheduler array path instead (``run_umbrella(windows=..., window_dir=...)`` +
``collect_window_samples``, one array task per window subset); this module is the single-job, intra-node
multi-GPU driver.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np


PREPARATION_FILE = "preparation.json"
WINDOW_DONE_FILE = "done.json"


def _atomic_write_json(path: Path, payload: dict) -> None:
    """Publish JSON last using a unique same-directory temporary file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def expected_prep_fingerprint(cfg: dict, workdir: Path, out: Path) -> str:
    """Preparation identity, excluding production/analysis-only FES settings."""
    from .pipeline import _expected_fp, _load_manifest
    stage = "swarm" if Path(out).name == "d_swarm" else "umbrella"
    wd = Path(workdir)
    prep_cfg = dict(cfg)
    prep_cfg["fes"] = {}
    return _expected_fp(prep_cfg, wd, stage, _load_manifest(wd))


def expected_prep_fingerprints(cfg: dict, workdir: Path, out: Path) -> tuple[str, ...]:
    """Current preparation identity plus the pre-separation legacy identity for validated reuse."""
    from .pipeline import _expected_fp, _load_manifest

    current = expected_prep_fingerprint(cfg, workdir, out)
    stage = "swarm" if Path(out).name == "d_swarm" else "umbrella"
    wd = Path(workdir)
    legacy = _expected_fp(cfg, wd, stage, _load_manifest(wd))
    return tuple(dict.fromkeys((current, legacy)))


def window_sampling_fingerprint(fes_cfg: dict, index: int) -> str:
    """Identity of the sampling protocol actually used by one production window."""
    from .fes import sampling_strides, window_steps_for, window_force_for

    n_steps = window_steps_for(fes_cfg, int(index))
    recording = int(fes_cfg.get("record_stride", 0) or 0) > 0
    sample_stride, record_stride, energy_stride = sampling_strides(
        fes_cfg, n_steps, recording)
    payload = {
        "window_force": np.asarray(window_force_for(fes_cfg, int(index))).tolist(),
        "window_equil_steps": int(fes_cfg.get("window_equil_steps", 0) or 0),
        "window_steps": n_steps,
        "sample_stride": sample_stride,
        "record_stride": record_stride,
        "energy_stride": energy_stride,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_preparation(
        out: Path, expected_fingerprint: Optional[str | Sequence[str]] = None) -> dict:
    """Load and validate the manifest-last preparation commit."""
    out = Path(out)
    path = out / PREPARATION_FILE
    if not path.exists():
        raise FileNotFoundError(f"umbrella preparation is incomplete: missing {path}")
    try:
        prep = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid umbrella preparation manifest {path}: {exc}") from exc
    required = {"generation", "fingerprint", "n_windows", "n_cv", "centers", "string_sha256"}
    missing = required - set(prep)
    if missing:
        raise RuntimeError(f"umbrella preparation manifest lacks {sorted(missing)}")
    migrate_to = None
    if expected_fingerprint is not None:
        expected_values = ([expected_fingerprint] if isinstance(expected_fingerprint, str)
                           else [str(value) for value in expected_fingerprint])
        accepted = set(expected_values)
        if prep["fingerprint"] not in accepted:
            raise RuntimeError(
                "umbrella preparation does not match the current config/release inputs; "
                "rerun --phase prepare")
        if len(expected_values) > 1:
            migrate_to = expected_values[0]
    images = np.load(out / "string_windows.npy")
    digest = hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest()
    if digest != prep["string_sha256"] or list(images.shape) != [prep["n_windows"], prep["n_cv"]]:
        raise RuntimeError("umbrella preparation string does not match its manifest; rerun prepare")
    if not np.allclose(images, np.asarray(prep["centers"], float), rtol=0.0, atol=1e-12):
        raise RuntimeError("umbrella preparation centers do not match its manifest; rerun prepare")
    missing_seeds = [i for i in range(int(prep["n_windows"]))
                     if not (out / "_seeds" / f"state_{i:04d}.npz").exists()]
    if missing_seeds:
        raise RuntimeError(f"umbrella preparation lacks seed states {missing_seeds[:12]}; rerun prepare")
    # A legacy full-FES fingerprint was accepted only because it exactly matches the current config.
    # Upgrade it after every payload check succeeds so later analysis or per-window length changes can
    # reuse this generation under the separated preparation identity. Concurrent readers write the same
    # JSON through unique atomic temporaries, so an array-start race remains safe.
    if migrate_to is not None and prep["fingerprint"] != migrate_to:
        prep = {**prep, "fingerprint": migrate_to}
        _atomic_write_json(path, prep)
    return prep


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


def persist_prep(out: Path, string, image_states, engine, prep_fingerprint: str,
                 logger=print) -> dict:
    """Persist seed payloads, then atomically publish their generation manifest last."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / PREPARATION_FILE
    manifest_path.unlink(missing_ok=True)
    images = np.asarray(string.images, float)
    if len(image_states) != len(images):
        raise ValueError(f"preparation has {len(images)} centers but {len(image_states)} seed states")
    tmp = out / f".string_windows.{uuid.uuid4().hex}.tmp.npy"
    np.save(tmp, images)
    os.replace(tmp, out / "string_windows.npy")
    seeds = out / "_seeds"
    seeds.mkdir(parents=True, exist_ok=True)
    for i, st in enumerate(image_states):
        engine.save_state_to(st, seeds / f"state_{i:04d}.npz")
    prep = {
        "generation": uuid.uuid4().hex,
        "fingerprint": str(prep_fingerprint),
        "n_windows": int(images.shape[0]),
        "n_cv": int(images.shape[1]),
        "centers": images.tolist(),
        "string_sha256": hashlib.sha256(np.ascontiguousarray(images).tobytes()).hexdigest(),
    }
    _atomic_write_json(manifest_path, prep)
    logger(f"[parallel] persisted {len(image_states)} window seed states -> {seeds}")
    return prep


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
        # CUDA_VISIBLE_DEVICES exposes one physical GPU as logical device 0 to torch and OpenMM's
        # CUDA/OpenCL platforms. Pin both OpenMM backends to that logical device explicitly.
        env["FESCAPE_OPENMM_DEVICE_INDEX"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        lf = open(logdir / f"window_{win:04d}.log", "w")
        cmd = [sys.executable, "-m", "fescape._window", "--config", config_path,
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
                     cfg: dict, logger=print) -> tuple:
    """Gather per-window subprocess output: the MBAR sample list, and (if recorded) one concatenated
    recording matching the serial TrajectoryRecorder output shape. Returns (samples, rec_summary)."""
    from .fes import window_steps_for, window_force_table

    out = Path(out)
    prep = load_preparation(
        out, expected_fingerprint=expected_prep_fingerprints(cfg, out.parent, out))
    if int(prep["n_windows"]) != int(n_windows):
        raise RuntimeError(f"prepared {prep['n_windows']} windows but collect requested {n_windows}")
    forces = window_force_table(cfg["fes"], n_windows, int(prep["n_cv"]))
    samples: List[np.ndarray] = []
    missing = []
    for i in range(n_windows):
        wdir = out / "_windows" / f"window_{i:04d}"
        f = wdir / "samples.npz"
        done_path = wdir / WINDOW_DONE_FILE
        if not done_path.exists():
            missing.append(i)
            continue
        try:
            marker = json.loads(done_path.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"window {i} has an invalid completion marker: {exc}") from exc
        expected_center = np.asarray(prep["centers"][i], float)
        expected_steps = window_steps_for(cfg["fes"], i)
        expected_sampling = window_sampling_fingerprint(cfg["fes"], i)
        if (marker.get("generation") != prep["generation"] or marker.get("index") != i
                or marker.get("requested_steps") != expected_steps
                or marker.get("completed_steps") != expected_steps
                or marker.get("sampling_fingerprint") != expected_sampling):
            raise RuntimeError(
                f"window {i} completion marker is stale or has the wrong sampling protocol")
        if not np.allclose(np.asarray(marker.get("center"), float), expected_center,
                           rtol=0.0, atol=1e-12):
            raise RuntimeError(f"window {i} completion marker has the wrong center")
        marker_force = np.asarray(marker.get("force_constants"), float)
        if marker_force.shape != forces[i].shape or not np.array_equal(marker_force, forces[i]):
            raise RuntimeError(f"window {i} completion marker has the wrong force constants")
        if int(marker.get("sample_stride", 0)) <= 0:
            raise RuntimeError(f"window {i} completion marker has an invalid sample stride")
        for stride_name in ("record_stride", "energy_stride"):
            if int(marker.get(stride_name, -1)) < 0:
                raise RuntimeError(f"window {i} completion marker has an invalid {stride_name}")
        if not f.exists():
            raise FileNotFoundError(f"window {i} marker exists but samples payload is missing: {f}")
        with np.load(f, allow_pickle=False) as payload:
            arr = np.asarray(payload["samples"], float)
            payload_index = int(payload["window"])
            payload_center = np.asarray(payload["center"], float)
            payload_generation = str(payload["generation"])
            payload_force = np.asarray(payload.get("force_constants"), float)
        if (payload_generation != prep["generation"] or payload_index != i
                or arr.ndim != 2 or arr.shape != (int(marker.get("n_samples", -1)),
                                                  int(prep["n_cv"]))
                or arr.shape[0] == 0 or not np.all(np.isfinite(arr))
                or payload_force.shape != forces[i].shape or not np.array_equal(payload_force, forces[i])
                or not np.allclose(payload_center, expected_center, rtol=0.0, atol=1e-12)):
            raise RuntimeError(f"window {i} samples do not match its current preparation/marker")
        if record:
            rec_npz, rec_nc = wdir / "rec.npz", wdir / "rec.nc"
            if not rec_npz.exists() or not rec_nc.exists():
                raise FileNotFoundError(
                    f"window {i} recording is incomplete: need both {rec_npz.name} and {rec_nc.name}")
            with np.load(rec_npz, allow_pickle=False) as rec:
                n_scalar = int(np.asarray(rec["cv"]).shape[0])
                if (n_scalar != int(marker.get("n_frames", -1))
                        or len(np.asarray(rec["window"])) != n_scalar
                        or len(np.asarray(rec["step"])) != n_scalar):
                    raise RuntimeError(f"window {i} scalar recording frame counts disagree")
            from netCDF4 import Dataset
            with Dataset(rec_nc, "r") as nc:
                n_coord = int(nc.variables["coordinates"].shape[0])
            if n_coord <= 0 or n_coord != n_scalar:
                raise RuntimeError(f"window {i} coordinate/scalar frame counts disagree")
        elif int(marker.get("n_frames", 0)) != 0:
            raise RuntimeError(f"window {i} recorded frames although fes.record_stride is disabled")
        samples.append(arr)
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {n_windows} windows lack current-generation completion markers "
            f"({missing[:12]}{'...' if len(missing) > 12 else ''}); cannot collect a PMF with a hole.")

    _collect_engine_provenance(out, n_windows)
    rec_summary = None
    if record:
        rec_summary = _concat_recordings(out, n_windows, label, topology, logger=logger)
    return samples, rec_summary


def _collect_engine_provenance(out: Path, n_windows: int) -> None:
    """Publish the physical identity of all contributing windows, never a stale serial identity."""
    paths = [Path(out) / "_windows" / f"window_{i:04d}" / "engine.json" for i in range(n_windows)]
    target = Path(out) / "engine.json"
    target.unlink(missing_ok=True)
    if not any(p.exists() for p in paths):
        return  # legacy recordings: downstream reports that physical provenance is unavailable
    if not all(p.exists() for p in paths):
        raise RuntimeError("engine provenance is missing from some contributing umbrella windows")
    records = [json.loads(p.read_text()) for p in paths]

    def identity(record):
        keys = ("mode", "cvs", "ml_atoms", "input_atom_count", "model", "precision",
                "model_sha256", "topology_sha256", "packages", "implementation", "adapter")
        result = {k: record.get(k) for k in keys}
        result["engine"] = {k: v for k, v in record.get("engine", {}).items()
                            if k not in ("device", "platform", "md_precision", "mlip_compile")}
        return result

    reference = identity(records[0])
    for i, record in enumerate(records[1:], 1):
        if identity(record) != reference:
            raise RuntimeError(f"window {i} used a different model or library identity; cannot combine PMFs")
    _atomic_write_json(target, {**records[0], "provenance_source": "all_production_windows",
                               "source_window_count": n_windows})


def _concat_recordings(out: Path, n_windows: int, label: str, topology: str, logger=print) -> dict:
    """Concatenate per-window rec.nc / rec.npz (in window order) into <label>.nc / <label>.npz, matching
    what the serial TrajectoryRecorder writes, so TS extraction and committor selection work unchanged."""
    from .fes import atomic_save_npz

    out = Path(out)
    nc_out = out / f"{label}.nc"
    npz_out = out / f"{label}.npz"
    tmp_nc = out / f".{nc_out.name}.{uuid.uuid4().hex}.tmp"
    traj = None
    scalar = {name: [] for name in
              ("energy", "energy_step", "energy_window", "cv", "step", "window")}
    n_frames = 0
    try:
        for i in range(n_windows):
            wdir = out / "_windows" / f"window_{i:04d}"
            rec_npz = wdir / "rec.npz"
            rec_nc = wdir / "rec.nc"
            if not rec_npz.exists():
                continue
            with np.load(rec_npz, allow_pickle=False) as d:
                for name in scalar:
                    if name in d:
                        scalar[name].append(np.asarray(d[name]))
            if not rec_nc.exists():
                continue
            from parmed.amber import NetCDFTraj
            from netCDF4 import Dataset
            with Dataset(rec_nc, "r") as src:
                coords = src.variables["coordinates"]
                n_src, n_atoms = int(coords.shape[0]), int(coords.shape[1])
                has_box = "cell_lengths" in src.variables and "cell_angles" in src.variables
                if traj is None:
                    traj = NetCDFTraj.open_new(str(tmp_nc), n_atoms, box=has_box)
                elif int(traj.atom) != n_atoms or bool(traj.hasbox) != has_box:
                    raise RuntimeError(f"window {i} NetCDF shape/box metadata differs from earlier windows")
                dst = traj._ncfile.variables
                for start in range(0, n_src, 64):
                    stop = min(start + 64, n_src)
                    dst["coordinates"][n_frames + start:n_frames + stop] = coords[start:stop]
                    if has_box:
                        dst["cell_lengths"][n_frames + start:n_frames + stop] = \
                            src.variables["cell_lengths"][start:stop]
                        dst["cell_angles"][n_frames + start:n_frames + stop] = \
                            src.variables["cell_angles"][start:stop]
                    if "time" in src.variables:
                        dst["time"][n_frames + start:n_frames + stop] = src.variables["time"][start:stop]
                n_frames += n_src
        if traj is not None:
            traj.close()
            traj = None
            os.replace(tmp_nc, nc_out)
    except BaseException:
        if traj is not None:
            traj.close()
        tmp_nc.unlink(missing_ok=True)
        raise

    def joined(name: str, dtype, empty_shape=(0,)):
        blocks = scalar[name]
        return np.concatenate(blocks, axis=0).astype(dtype, copy=False) if blocks else np.zeros(empty_shape, dtype)

    cv_blocks = scalar["cv"]
    cv = np.concatenate(cv_blocks, axis=0).astype(float, copy=False) if cv_blocks else np.zeros((0, 0))
    atomic_save_npz(
        npz_out,
        energy=joined("energy", float),
        energy_step=joined("energy_step", int),
        energy_window=joined("energy_window", int),
        cv=cv,
        step=joined("step", int),
        window=joined("window", int),
    )
    logger(f"[parallel] concatenated {n_frames} recorded frames -> {nc_out.name}")
    return {"nc": str(nc_out) if n_frames else None, "npz": str(npz_out), "n_frames": n_frames,
            "n_energy": len(joined("energy", float))}
