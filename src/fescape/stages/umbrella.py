"""Stage — `fescape umbrella`: PMF along a user-defined FIXED reaction coordinate (no path optimization).

The window string is built from ``reaction_path`` (CV-space waypoints; single segment = concerted,
multiple = multi-step), each window is seeded by chained restrained equilibration along that path, and
the shared free-energy back end records frames, runs MBAR, and extracts the TS structure(s).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .release import release_output
from ..rxnpath import build_fixed_string


def umbrella_output(workdir: Path) -> Path:
    # FES artifact (written only when do_fes) is the completion sentinel, not string_final.npy.
    return Path(workdir) / "d_umbrella" / "fes.npz"


def _invalidate_published_preparation(out: Path) -> None:
    """Make an attempted re-prepare fail closed before any GPU/seed work starts."""
    (Path(out) / "preparation.json").unlink(missing_ok=True)


def _initialize_fixed_umbrella(cfg: dict, workdir: Path, logger=print):
    """Build the fixed string and its serially chained seed states."""
    from fescape.cvsetup import build_cvset, read_state_ang
    from fescape.smwst import SMwSTRunner
    from fescape.engines.openmm_nnpmm import OpenMMEngine

    rel_r = str(release_output(workdir, "R"))
    rel_p = str(release_output(workdir, "P"))
    for p in (rel_r, rel_p):
        if not Path(p).exists():
            raise FileNotFoundError(f"release output missing: {p}")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    k = float(cfg["restraint_force_k"])
    react, box_r = read_state_ang(rel_r, cfg["topology"])
    prod, box_p = read_state_ang(rel_p, cfg["topology"])
    z0, z1 = cvset.value(react, box_r), cvset.value(prod, box_p)

    string, seg_bounds = build_fixed_string(cfg.get("reaction_path") or {}, cvset.periods, z0, z1)
    logger(f"[umbrella] {len(string.images)} windows over {len(seg_bounds)} segment(s); "
           f"endpoints R={np.round(z0, 3)} P={np.round(z1, 3)}")

    out = Path(workdir) / "d_umbrella"
    out.mkdir(parents=True, exist_ok=True)
    # A same-config retry has the same fingerprint. Remove its old publication marker before doing
    # anything that can fail, otherwise a failed retry could leave the previous seed generation usable by
    # `--phase window` despite the just-observed placement/build failure.
    _invalidate_published_preparation(out)
    engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=rel_r, engine_kw=cfg["engine"])
    engine.build(positions_ang=react)

    # seed each window by chained restrained equilibration along the fixed path (no SMwST iterations)
    runner = SMwSTRunner(engine, cvset, string, k=k, swarm_kw=cfg["swarm"], smwst_kw=cfg["smwst"],
                         outdir=out / "init", logger=logger)
    runner.initialize(react)
    diag = _validate_seed_placement(
        cvset, string.images, runner.image_cvs,
        cfg["swarm"].get("seed_max_spacing_fraction"), out, logger=logger)
    if not bool(np.all(diag["accepted"])):
        bad = np.flatnonzero(~diag["accepted"])
        detail = ", ".join(
            f"{i}:error={diag['error_norm'][i]:.3f}>limit={diag['max_error'][i]:.3f}"
            for i in bad[:12])
        raise RuntimeError(
            f"umbrella seed placement failed for {len(bad)} window(s) ({detail}). "
            "The seed relaxed away from its requested center before production. Increase "
            "restraint_force_k or swarm.steer_steps, and/or add closer path windows; do not continue "
            "to MBAR with duplicated or basin-collapsed seeds.")

    return out, cvset, string, seg_bounds, engine, runner.image_states


def _validate_seed_placement(cvset, centers, achieved, max_spacing_fraction, out, logger=print) -> dict:
    """Measure seed-to-target error and reject seeds that collapse toward an adjacent window."""
    from ..fes import atomic_save_npz

    centers = np.asarray(centers, float)
    achieved = np.asarray(achieved, float)
    if achieved.shape != centers.shape:
        raise ValueError(
            f"seed CV shape {achieved.shape} does not match umbrella centers {centers.shape}")
    error = cvset.diff(achieved, centers)
    error_norm = np.linalg.norm(error, axis=1)
    if len(centers) < 2:
        local_spacing = np.full(len(centers), np.inf)
    else:
        spacing = cvset.distance(centers[1:], centers[:-1])
        local_spacing = np.empty(len(centers), float)
        local_spacing[0], local_spacing[-1] = spacing[0], spacing[-1]
        if len(centers) > 2:
            local_spacing[1:-1] = np.minimum(spacing[:-1], spacing[1:])
    fraction = None if max_spacing_fraction is None else float(max_spacing_fraction)
    max_error = (np.full(len(centers), np.inf) if fraction is None or fraction <= 0
                 else fraction * local_spacing)
    accepted = np.isfinite(error_norm) & (error_norm <= max_error)
    atomic_save_npz(
        Path(out) / "seed_diagnostics.npz",
        targets=centers, achieved=achieved, error=error, error_norm=error_norm,
        local_spacing=local_spacing, max_error=max_error, accepted=accepted,
        max_spacing_fraction=np.asarray(np.nan if fraction is None else fraction),
    )
    logger(
        f"[umbrella seed] method placement: {int(np.count_nonzero(accepted))}/{len(accepted)} accepted; "
        f"max error={float(np.max(error_norm)):.3f} CV units")
    return {
        "targets": centers, "achieved": achieved, "error": error, "error_norm": error_norm,
        "local_spacing": local_spacing, "max_error": max_error, "accepted": accepted,
    }


def run_umbrella_method(cfg: dict, workdir: Path, do_fes: bool = True, logger=print) -> Path:
    out, cvset, string, seg_bounds, engine, image_states = _initialize_fixed_umbrella(
        cfg, workdir, logger=logger)
    try:
        _run_or_fan_out(cfg, out, cvset, string, engine, image_states, do_fes, logger,
                        label="umbrella", segment_bounds=seg_bounds,
                        config_path=cfg.get("_config_path"))
    finally:
        engine.close()
    logger(f"[umbrella] done -> {out}")
    return umbrella_output(workdir)


def prepare_umbrella_method(cfg: dict, workdir: Path, logger=print) -> Path:
    """Run chained initialization once and publish generation-bound array inputs."""
    from .. import parallel as par
    from ..fes import atomic_save_npz

    out, _cvset, string, seg_bounds, engine, image_states = _initialize_fixed_umbrella(
        cfg, workdir, logger=logger)
    try:
        prep_fp = par.expected_prep_fingerprint(cfg, Path(workdir), out)
        prep = par.persist_prep(out, string, image_states, engine, prep_fingerprint=prep_fp,
                                logger=logger)
        atomic_save_npz(out / "prepare_meta.npz",
                        generation=np.asarray(prep["generation"]),
                        segment_bounds=np.asarray(seg_bounds, int))
    finally:
        engine.close()
    logger(f"[umbrella prepare] ready: {prep['n_windows']} windows, generation={prep['generation']}")
    return out


def run_umbrella_window(cfg: dict, workdir: Path, window: int, logger=print) -> Path:
    """Run exactly one prepared window, suitable for a scheduler array task."""
    from .._window import main as window_main

    out = Path(workdir) / "d_umbrella"
    argv = ["--config", str(cfg["_config_path"]), "--workdir", str(workdir), "--out", str(out),
            "--window", str(int(window)), "--array-task"]
    rc = window_main(argv)
    if rc:
        raise RuntimeError(f"umbrella window {window} failed with exit status {rc}")
    return out / "_windows" / f"window_{int(window):04d}"


def collect_umbrella_method(cfg: dict, workdir: Path, logger=print) -> Path:
    """Validate every current-generation window, then run one MBAR/TS finalize pass."""
    from .. import parallel as par
    from ..cvsetup import build_cvset
    from ..fe_core import finalize_fes
    from ..string import String

    out = Path(workdir) / "d_umbrella"
    cvset = build_cvset(cfg["cvs"])
    prep = par.load_preparation(
        out, expected_fingerprint=par.expected_prep_fingerprints(cfg, Path(workdir), out))
    images = np.load(out / "string_windows.npy")
    string = String(images, periods=cvset.periods)
    with np.load(out / "prepare_meta.npz", allow_pickle=False) as meta:
        if str(meta["generation"]) != prep["generation"]:
            raise RuntimeError("umbrella segment metadata is stale; rerun --phase prepare")
        segment_bounds = np.asarray(meta["segment_bounds"], int).tolist()
    record = int(cfg["fes"].get("record_stride", 0) or 0) > 0
    samples, rec_summary = par.collect_parallel(
        out, len(images), "umbrella", cfg["topology"], record, cfg=cfg, logger=logger)
    finalize_fes(cfg, out, cvset, string, samples, rec_summary, logger=logger,
                 label="umbrella", segment_bounds=segment_bounds)
    logger(f"[umbrella collect] done -> {out}")
    return umbrella_output(workdir)


def _run_or_fan_out(cfg, out, cvset, string, engine, image_states, do_fes, logger,
                    label, segment_bounds, config_path):
    """Serial in-process sampling (max_workers=1, default) OR per-window subprocess fan-out over GPUs.

    The chained initialization already ran serially in the parent; only the independent production
    sampling is parallelized."""
    from ..fe_core import run_production_fes, finalize_fes

    n_windows = len(string.images)
    workers = int(cfg["fes"].get("max_workers", 1) or 1)
    if workers <= 1 or n_windows < 2 or not do_fes:
        run_production_fes(cfg, out, cvset, string, engine, image_states, do_fes, logger,
                           label=label, segment_bounds=segment_bounds)
        return
    if not config_path:
        raise ValueError("parallel windows need the config file path (cfg['_config_path']); "
                         "run via the `fescape` CLI, or set fes.max_workers=1 for the in-process loop.")
    from .. import parallel as par
    # persist the string + seed states, free the parent's GPU, then fan out
    prep_fp = par.expected_prep_fingerprint(cfg, Path(out).parent, Path(out))
    par.persist_prep(Path(out), string, image_states, engine, prep_fingerprint=prep_fp, logger=logger)
    engine.close()
    del engine
    logger("[parallel] released the parent engine before window fan-out")
    par.run_windows_parallel(str(config_path), Path(out), n_windows, cfg, logger=logger)
    record = int(cfg["fes"].get("record_stride", 0) or 0) > 0
    samples, rec_summary = par.collect_parallel(Path(out), n_windows, label, cfg["topology"],
                                                record, cfg=cfg, logger=logger)
    finalize_fes(cfg, Path(out), cvset, string, samples, rec_summary, logger=logger,
                 label=label, segment_bounds=segment_bounds)
