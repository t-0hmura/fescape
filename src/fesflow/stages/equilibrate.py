"""Stage 2 — equilibrate each endpoint: NVT heat then NPT with DESCENDING positional restraints on the
solute heavy atoms (a harmonic tether, NOT freezing). Full PME box."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .._omm import (make_system, build_context, set_positions, save_rst7,
                    add_position_restraint, solute_heavy_indices, _omm, KPOS_KCALA2_TO_KJNM2)
from .minimize import min_output


def eq_output(workdir: Path, endpoint: str) -> Path:
    return Path(workdir) / "b_eq" / endpoint / "eq.rst7"


def _ps_to_steps(ps: float, dt_fs: float) -> int:
    return max(1, int(round(ps * 1000.0 / dt_fs)))


def run_equilibrate(cfg: dict, endpoint: str, workdir: Path, logger=print) -> Path:
    mm, app, unit = _omm()
    md = cfg["md"]
    eq = md["equilibrate"]
    dt = eq.get("timestep_fs", 2.0)
    src = min_output(workdir, endpoint)
    if not src.exists():
        raise FileNotFoundError(f"minimize output missing for {endpoint}: {src}")

    prm, system = make_system(cfg["topology"], md)
    inp = app.AmberInpcrdFile(str(src))
    ref_ang = np.asarray(inp.positions.value_in_unit(unit.angstrom))
    heavy = solute_heavy_indices(prm.topology)
    restraint = add_position_restraint(system, ref_ang, heavy)
    system.addForce(mm.MonteCarloBarostat(md["pressure_bar"] * unit.bar,
                                          md["temperature_K"] * unit.kelvin, 25))

    md_dt = dict(md); md_dt["timestep_fs"] = dt
    ctx, integ, plat = build_context(system, md_dt, cfg["engine"]["platform"], cfg["engine"]["precision"])
    logger(f"[equilibrate {endpoint}] platform={plat}, {len(heavy)} restrained heavy atoms")
    set_positions(ctx, inp.positions, inp.boxVectors)

    # NVT heat with the stiffest restraint, then NPT with descending restraint weights
    ctx.setParameter("kpos", eq["restraint_weights"][0] * KPOS_KCALA2_TO_KJNM2)
    ctx.setVelocitiesToTemperature(md["temperature_K"] * unit.kelvin, 20240601)
    integ.step(_ps_to_steps(eq["nvt_ps"], dt))
    for w in eq["restraint_weights"]:
        ctx.setParameter("kpos", w * KPOS_KCALA2_TO_KJNM2)
        integ.step(_ps_to_steps(eq["per_stage_ps"], dt))
    logger(f"[equilibrate {endpoint}] restraint ramp done ({eq['restraint_weights']})")

    out = eq_output(workdir, endpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_rst7(ctx, cfg["topology"], str(out))
    logger(f"[equilibrate {endpoint}] -> {out}")
    return out
