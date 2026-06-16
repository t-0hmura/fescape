"""Stage 1 — MM energy minimization of each endpoint (full PME box, nothing frozen)."""
from __future__ import annotations

from pathlib import Path

from .._omm import make_system, build_context, set_positions, save_rst7, _omm


def min_output(workdir: Path, endpoint: str) -> Path:
    return Path(workdir) / "a_min" / endpoint / "min.rst7"


def run_minimize(cfg: dict, endpoint: str, workdir: Path, logger=print) -> Path:
    mm, app, unit = _omm()
    md = cfg["md"]
    coords = cfg["reactant"] if endpoint == "R" else cfg["product"]
    prm, system = make_system(cfg["topology"], md)
    inp = (app.AmberInpcrdFile(coords) if coords.endswith((".rst7", ".inpcrd", ".ncrst"))
           else app.PDBFile(coords))
    ctx, integ, plat = build_context(system, md, cfg["engine"]["platform"], cfg["engine"]["precision"])
    logger(f"[minimize {endpoint}] platform={plat}")
    set_positions(ctx, inp.positions, inp.boxVectors)
    mm.LocalEnergyMinimizer.minimize(ctx, maxIterations=int(md["minimize"]["steps"]))
    out = min_output(workdir, endpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_rst7(ctx, cfg["topology"], str(out))
    logger(f"[minimize {endpoint}] -> {out}")
    return out
