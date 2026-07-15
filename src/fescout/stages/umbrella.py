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
from ..fe_core import run_production_fes


def umbrella_output(workdir: Path) -> Path:
    # FES artifact (written only when do_fes) is the completion sentinel, not string_final.npy.
    return Path(workdir) / "d_umbrella" / "fes.npz"


def run_umbrella_method(cfg: dict, workdir: Path, do_fes: bool = True, logger=print) -> Path:
    from swarmfes.config import build_cvset, read_positions_ang
    from swarmfes.smwst import SMwSTRunner
    from swarmfes.engines.openmm_nnpmm import OpenMMEngine

    rel_r = str(release_output(workdir, "R"))
    rel_p = str(release_output(workdir, "P"))
    for p in (rel_r, rel_p):
        if not Path(p).exists():
            raise FileNotFoundError(f"release output missing: {p}")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    k = float(cfg.get("restraint_force_k", 60.0))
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

    run_production_fes(cfg, out, cvset, string, engine, runner.image_states, do_fes, logger,
                       label="umbrella", segment_bounds=seg_bounds)
    logger(f"[umbrella] done -> {out}")
    return umbrella_output(workdir)
