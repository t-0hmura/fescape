"""Stage — `fescape string`: ML/MM swarm-string (SMwST) FES, seeded from the released endpoints.

SMwST optimizes the window path; the shared free-energy back end then records frames, runs MBAR, and
extracts the TS structure(s). (Kept as ``run_swarm`` / ``swarm_output`` for the pipeline registry.)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .release import release_output
from .umbrella import _run_or_fan_out


def swarm_output(workdir: Path) -> Path:
    # the FES artifact (written only when do_fes) is the completion sentinel — NOT string_final.npy,
    # which `--no-fes` also writes, so `--no-fes` must not count the stage as FES-complete.
    return Path(workdir) / "d_swarm" / "fes.npz"


def _optimize_string(cfg: dict, workdir: Path, logger=print):
    """Optimize the finite-temperature string and retain its final per-image seed states."""
    from fescape.cvsetup import build_cvset, read_state_ang
    from fescape.string import String
    from fescape.smwst import SMwSTRunner
    from fescape.engines.openmm_nnpmm import OpenMMEngine
    from fescape import analysis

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
    logger(f"[string] {len(cvset)} CVs, ML region {len(ml_atoms)} atoms; "
           f"endpoint CVs R={np.round(z0,3)} P={np.round(z1,3)}")

    n_images = cfg["smwst"]["n_images"]
    intermediates = cfg.get("intermediates")
    if intermediates:
        # initial path through R -> intermediates -> P (better SMwST start for multi-step reactions)
        from ..rxnpath import initial_string_from_structures
        struct_paths = [rel_r] + [str(p) for p in intermediates] + [rel_p]
        string = initial_string_from_structures(struct_paths, cvset, cfg["topology"], n_images)
        logger(f"[string] initial path through {len(struct_paths)} structures "
               f"({len(intermediates)} intermediate(s))")
    else:
        string = String.linear(z0, z1, n_images, periods=cvset.periods)
    engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=rel_r, engine_kw=cfg["engine"])
    engine.build(positions_ang=react)
    out = Path(workdir) / "d_swarm"
    out.mkdir(parents=True, exist_ok=True)
    # A failed re-optimization must not leave an older set of scheduler-array seeds collectable.
    (out / "preparation.json").unlink(missing_ok=True)

    runner = SMwSTRunner(engine, cvset, string, k=k, swarm_kw=cfg["swarm"],
                         smwst_kw=cfg["smwst"], outdir=out / "smwst", logger=logger)
    total = runner.max_swarm_steps()
    dt = float(cfg["engine"]["timestep_fs"])
    logger(f"[string] plan: up to {runner.cfg['n_iterations']} iterations x {len(string.images)} images "
           f"x ({runner.sw['equil_steps']} + {runner.sw['n_swarm']} x "
           f"({runner.sw['equil_steps']} + {runner.sw['swarm_steps']})) = {total:,} MD steps "
           f"(~{total * dt / 1e6:.2f} ns at {dt:g} fs); stops early on convergence")
    res = runner.run(init_positions=react)
    try:
        analysis.plot_convergence(res.history, out / "convergence.png")
    except Exception as exc:  # convergence plot is a best-effort extra
        logger(f"[string] skipped convergence plot: {exc}")
    return out, cvset, res.string, engine, runner.image_states, res


def run_swarm(cfg: dict, workdir: Path, do_fes: bool = True, logger=print) -> Path:
    out, cvset, string, engine, image_states, res = _optimize_string(
        cfg, workdir, logger=logger)
    try:
        _run_or_fan_out(cfg, out, cvset, string, engine, image_states, do_fes, logger,
                        label="string", segment_bounds=None, config_path=cfg.get("_config_path"))
    finally:
        engine.close()
    logger(f"[string] done (converged={res.converged}, {res.n_iterations} iters) -> {out}")
    return swarm_output(workdir)


def prepare_swarm_method(cfg: dict, workdir: Path, logger=print) -> Path:
    """Optimize the path once and publish generation-bound scheduler-array inputs."""
    from .. import parallel as par
    from ..fes import atomic_save_npz

    out, _cvset, string, engine, image_states, res = _optimize_string(
        cfg, workdir, logger=logger)
    try:
        prep_fp = par.expected_prep_fingerprint(cfg, Path(workdir), out)
        prep = par.persist_prep(
            out, string, image_states, engine, prep_fingerprint=prep_fp, logger=logger)
        atomic_save_npz(
            out / "prepare_meta.npz",
            generation=np.asarray(prep["generation"]),
            converged=np.asarray(res.converged),
            n_iterations=np.asarray(res.n_iterations),
        )
    finally:
        engine.close()
    logger(
        f"[string prepare] ready: {prep['n_windows']} windows, "
        f"generation={prep['generation']}, converged={res.converged}")
    return out


def run_swarm_window(cfg: dict, workdir: Path, window: int, logger=print) -> Path:
    """Run exactly one prepared string window, suitable for a scheduler array task."""
    from .._window import main as window_main

    out = Path(workdir) / "d_swarm"
    argv = ["--config", str(cfg["_config_path"]), "--workdir", str(workdir), "--out", str(out),
            "--window", str(int(window)), "--array-task"]
    rc = window_main(argv)
    if rc:
        raise RuntimeError(f"string window {window} failed with exit status {rc}")
    return out / "_windows" / f"window_{int(window):04d}"


def collect_swarm_method(cfg: dict, workdir: Path, logger=print) -> Path:
    """Validate every prepared string window, then run one MBAR/TS finalize pass."""
    from .. import parallel as par
    from ..cvsetup import build_cvset
    from ..fe_core import finalize_fes
    from ..string import String

    out = Path(workdir) / "d_swarm"
    cvset = build_cvset(cfg["cvs"])
    prep = par.load_preparation(
        out, expected_fingerprint=par.expected_prep_fingerprints(cfg, Path(workdir), out))
    images = np.load(out / "string_windows.npy")
    string = String(images, periods=cvset.periods)
    with np.load(out / "prepare_meta.npz", allow_pickle=False) as meta:
        if str(meta["generation"]) != prep["generation"]:
            raise RuntimeError("string preparation metadata is stale; rerun string --phase prepare")
    record = int(cfg["fes"].get("record_stride", 0) or 0) > 0
    samples, rec_summary = par.collect_parallel(
        out, len(images), "string", cfg["topology"], record, cfg=cfg, logger=logger)
    finalize_fes(
        cfg, out, cvset, string, samples, rec_summary, logger=logger,
        label="string", segment_bounds=None)
    logger(f"[string collect] done -> {out}")
    return swarm_output(workdir)
