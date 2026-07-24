"""Stage — `fescout umbrella`: PMF along a user-defined FIXED reaction coordinate (no path optimization).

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


def run_umbrella_method(cfg: dict, workdir: Path, do_fes: bool = True, logger=print) -> Path:
    from fescout.cvsetup import build_cvset, read_positions_ang
    from fescout.smwst import SMwSTRunner
    from fescout.engines.openmm_nnpmm import OpenMMEngine

    rel_r = str(release_output(workdir, "R"))
    rel_p = str(release_output(workdir, "P"))
    for p in (rel_r, rel_p):
        if not Path(p).exists():
            raise FileNotFoundError(f"release output missing: {p}")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    k = float(cfg["restraint_force_k"])
    react = read_positions_ang(rel_r, cfg["topology"])
    prod = read_positions_ang(rel_p, cfg["topology"])
    z0, z1 = cvset.value(react), cvset.value(prod)

    string, seg_bounds = build_fixed_string(cfg.get("reaction_path") or {}, cvset.periods, z0, z1)
    logger(f"[umbrella] {len(string.images)} windows over {len(seg_bounds)} segment(s); "
           f"endpoints R={np.round(z0, 3)} P={np.round(z1, 3)}")

    engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=rel_r, engine_kw=cfg["engine"])
    engine.build(positions_ang=react)
    out = Path(workdir) / "d_umbrella"
    out.mkdir(parents=True, exist_ok=True)

    # seed each window by chained restrained equilibration along the fixed path (no SMwST iterations)
    runner = SMwSTRunner(engine, cvset, string, k=k, swarm_kw=cfg["swarm"], smwst_kw=cfg["smwst"],
                         outdir=out / "init", logger=logger)
    runner.initialize(react)

    _run_or_fan_out(cfg, out, cvset, string, engine, runner.image_states, do_fes, logger,
                    label="umbrella", segment_bounds=seg_bounds,
                    config_path=cfg.get("_config_path"))
    logger(f"[umbrella] done -> {out}")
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
                         "run via the `fescout` CLI, or set fes.max_workers=1 for the in-process loop.")
    from .. import parallel as par
    # persist the string + seed states, free the parent's GPU, then fan out
    par.persist_prep(Path(out), string, image_states, engine, logger=logger)
    del engine
    par.run_windows_parallel(str(config_path), Path(out), n_windows, cfg, logger=logger)
    record = int(cfg["fes"].get("record_stride", 0) or 0) > 0
    samples, rec_summary = par.collect_parallel(Path(out), n_windows, label, cfg["topology"],
                                                record, logger=logger)
    finalize_fes(cfg, Path(out), cvset, string, samples, rec_summary, logger=logger,
                 label=label, segment_bounds=segment_bounds)
