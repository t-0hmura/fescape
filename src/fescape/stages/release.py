"""Stage 3 — restraint-release: unrestrained NPT MD from the equilibrated endpoint, so the structure
relaxes to its true MM-equilibrated state before the ML/MM swarm-string. Full PME box, nothing frozen."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .._omm import make_system, build_context, save_rst7, _omm, apply_prep_holds
from .equilibrate import eq_output


def release_output(workdir: Path, endpoint: str) -> Path:
    return Path(workdir) / "c_release" / endpoint / "rel.rst7"


def _ps_to_steps(ps: float, dt_fs: float) -> int:
    return max(1, int(round(ps * 1000.0 / dt_fs)))


def run_release(cfg: dict, endpoint: str, workdir: Path, logger=print) -> Path:
    mm, app, unit = _omm()
    md = cfg["md"]
    rel = md["release"]
    dt = rel.get("timestep_fs", 2.0)
    src = eq_output(workdir, endpoint)
    if not src.exists():
        raise FileNotFoundError(f"equilibrate output missing for {endpoint}: {src}")

    prm, system = make_system(cfg["topology"], md)  # no restraint force (released)
    system.addForce(mm.MonteCarloBarostat(md["pressure_bar"] * unit.bar,
                                          md["temperature_K"] * unit.kelvin, 25))
    inp = app.AmberInpcrdFile(str(src))
    # hold the reactive region (+ any user distance restraints) so the unrestrained NPT relaxes only the
    # solvent, not the reactive geometry (release was the main endpoint-drift source without this)
    ref_ang = np.asarray(inp.positions.value_in_unit(unit.angstrom))
    box = inp.boxVectors
    apply_prep_holds(system, ref_ang, cfg.get("ml_region"), md, np.asarray(box.value_in_unit(unit.angstrom)))
    md_dt = dict(md); md_dt["timestep_fs"] = dt
    from ..backends import resolve_md_precision
    ctx, integ, plat = build_context(system, md_dt, cfg["engine"]["platform"], resolve_md_precision(cfg["engine"]),
                                     positions=inp.positions, box=inp.boxVectors,
                                     device=cfg["engine"].get("device", "auto"), logger=logger)
    logger(f"[release {endpoint}] platform={plat}, {rel['ps']} ps unrestrained NPT")
    ctx.setVelocitiesToTemperature(md["temperature_K"] * unit.kelvin, 20240602)
    integ.step(_ps_to_steps(rel["ps"], dt))

    out = release_output(workdir, endpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_rst7(ctx, cfg["topology"], str(out))
    logger(f"[release {endpoint}] -> {out}")
    return out
