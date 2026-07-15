"""Stage 1 — MM energy minimization of each endpoint (full PME box, nothing frozen)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .._omm import (make_system, build_context, set_positions, save_rst7, input_box, _omm,
                    add_ml_restraint, add_distance_restraints)


def min_output(workdir: Path, endpoint: str) -> Path:
    return Path(workdir) / "a_min" / endpoint / "min.rst7"


def run_minimize(cfg: dict, endpoint: str, workdir: Path, logger=print) -> Path:
    mm, app, unit = _omm()
    md = cfg["md"]
    coords = cfg["reactant"] if endpoint == "R" else cfg["product"]
    prm, system = make_system(cfg["topology"], md)
    inp = (app.AmberInpcrdFile(coords) if coords.endswith((".rst7", ".inpcrd", ".ncrst"))
           else app.PDBFile(coords))
    box = input_box(inp)
    if box is None:
        raise ValueError(
            f"{endpoint} input {coords} has no periodic box; fescout runs PME and requires an MD-ready "
            "(solvated, boxed) input. Build the box + AMBER parameters before running fescout.")
    # HOLD the reactive region (+ any user distance restraints) at the input geometry so minimization
    # relaxes only the solvent/environment, not the (MM-unrepresentable) reactant/product bonding.
    ref_ang = np.asarray(inp.positions.value_in_unit(unit.angstrom))
    add_ml_restraint(system, ref_ang, [int(a) for a in cfg.get("ml_region", [])],
                     float(md.get("ml_restraint_k", 10.0)))
    add_distance_restraints(system, ref_ang, md.get("restraints"))
    ctx, integ, plat = build_context(system, md, cfg["engine"]["platform"], cfg["engine"]["precision"])
    logger(f"[minimize {endpoint}] platform={plat}")
    set_positions(ctx, inp.positions, box)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=int(md["minimize"]["steps"]))
    out = min_output(workdir, endpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_rst7(ctx, cfg["topology"], str(out))
    logger(f"[minimize {endpoint}] -> {out}")
    return out
