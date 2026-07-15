"""Stage 2 — equilibrate each endpoint: NVT heat then NPT with DESCENDING positional restraints on the
solute heavy atoms (a harmonic tether, NOT freezing). Full PME box."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .._omm import (make_system, build_context, set_positions, save_rst7, input_box,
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

    inp = app.AmberInpcrdFile(str(src))
    ref_ang = np.asarray(inp.positions.value_in_unit(unit.angstrom))
    box = input_box(inp)
    md_dt = dict(md); md_dt["timestep_fs"] = dt
    plat_name, prec = cfg["engine"]["platform"], cfg["engine"]["precision"]
    k_stiff = eq["restraint_weights"][0] * KPOS_KCALA2_TO_KJNM2

    # --- NVT heat: constant volume (no barostat) under the stiffest restraint, so the box does NOT move
    # while velocities are randomized from cold — that is what "NVT heat" means; a barostat here would
    # already be doing NPT. ---
    prm, system = make_system(cfg["topology"], md)
    heavy = solute_heavy_indices(prm.topology)
    add_position_restraint(system, ref_ang, heavy)
    ctx, integ, plat = build_context(system, md_dt, plat_name, prec)
    logger(f"[equilibrate {endpoint}] platform={plat}, {len(heavy)} restrained heavy atoms; NVT heat")
    set_positions(ctx, inp.positions, box)
    ctx.setParameter("kpos", k_stiff)
    ctx.setVelocitiesToTemperature(md["temperature_K"] * unit.kelvin, 20240601)
    integ.step(_ps_to_steps(eq["nvt_ps"], dt))
    heated = ctx.getState(getPositions=True, getVelocities=True)

    # --- NPT restraint ramp: barostat on, descending restraint weights; the box now relaxes to 1 bar. ---
    _prm2, system2 = make_system(cfg["topology"], md)
    add_position_restraint(system2, ref_ang, heavy)
    system2.addForce(mm.MonteCarloBarostat(md["pressure_bar"] * unit.bar,
                                           md["temperature_K"] * unit.kelvin, 25))
    ctx2, integ2, _ = build_context(system2, md_dt, plat_name, prec)
    ctx2.setPeriodicBoxVectors(*heated.getPeriodicBoxVectors())
    ctx2.setPositions(heated.getPositions())
    ctx2.setVelocities(heated.getVelocities())
    for w in eq["restraint_weights"]:
        ctx2.setParameter("kpos", w * KPOS_KCALA2_TO_KJNM2)
        integ2.step(_ps_to_steps(eq["per_stage_ps"], dt))
    logger(f"[equilibrate {endpoint}] NPT restraint ramp done ({eq['restraint_weights']})")

    out = eq_output(workdir, endpoint)
    out.parent.mkdir(parents=True, exist_ok=True)
    save_rst7(ctx2, cfg["topology"], str(out))
    logger(f"[equilibrate {endpoint}] -> {out}")
    return out
