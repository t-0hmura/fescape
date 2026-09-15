"""Stage 2 — equilibrate each endpoint: NVT heat then NPT with DESCENDING positional restraints on the
solute heavy atoms (a harmonic tether, NOT freezing). Full PME box."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .._omm import (make_system, build_context, save_rst7, input_box,
                    add_position_restraint, apply_prep_holds,
                    solute_heavy_indices, _omm, KPOS_KCALA2_TO_KJNM2)
from .minimize import min_output


def eq_output(workdir: Path, endpoint: str) -> Path:
    return Path(workdir) / "b_eq" / endpoint / "eq.rst7"


def _ps_to_steps(ps: float, dt_fs: float) -> int:
    return max(1, int(round(ps * 1000.0 / dt_fs)))


def _restrained_atoms(md: dict, topology):
    """Atom indices for the equilibration positional restraint, per ``md.restraint_mask``."""
    mask = md.get("restraint_mask", "solute_heavy")
    if mask in ("solute_heavy", "protein_heavy"):   # "protein_heavy" kept as an alias for back-compat
        return solute_heavy_indices(topology)
    if mask in ("none", "None", None):
        return []
    raise ValueError(f"unknown md.restraint_mask {mask!r}; use 'solute_heavy' or 'none'")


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
    from ..backends import resolve_md_precision
    plat_name, prec = cfg["engine"]["platform"], resolve_md_precision(cfg["engine"])
    dev = cfg["engine"].get("device", "auto")
    k_stiff = eq["restraint_weights"][0] * KPOS_KCALA2_TO_KJNM2

    # --- NVT heat: constant volume (no barostat) under the stiffest restraint, so the box does NOT move
    # while velocities are randomized from cold — that is what "NVT heat" means; a barostat here would
    # already be doing NPT. ---
    ml_atoms = cfg.get("ml_region")
    prm, system = make_system(cfg["topology"], md)
    heavy = _restrained_atoms(md, prm.topology)
    add_position_restraint(system, ref_ang, heavy)  # 0 atoms => an unrestrained ("none") equilibration
    apply_prep_holds(system, ref_ang, ml_atoms, md, np.asarray(box.value_in_unit(unit.angstrom)))            # freeze/hold the reactive geometry
    ctx, integ, plat = build_context(system, md_dt, plat_name, prec, positions=inp.positions, box=box,
                                     device=dev, logger=logger)
    logger(f"[equilibrate {endpoint}] platform={plat}, {len(heavy)} restrained heavy atoms; NVT heat")
    ctx.setParameter("kpos", k_stiff)
    # Gentle temperature ramp (low -> T over the nvt_ps window) rather than assigning full-T velocities in
    # one shot: a raw (never-MD'd) box NaNs on the first NVT step when cold atoms are kicked straight to T.
    T_final = md["temperature_K"]
    nvt_steps = _ps_to_steps(eq["nvt_ps"], dt)
    ramp = np.linspace(min(50.0, T_final), T_final, 6)
    ctx.setVelocitiesToTemperature(ramp[0] * unit.kelvin, 20240601)
    per = max(1, nvt_steps // len(ramp))
    for T in ramp:
        integ.setTemperature(float(T) * unit.kelvin)
        integ.step(per)
    integ.setTemperature(T_final * unit.kelvin)
    heated = ctx.getState(getPositions=True, getVelocities=True)
    del ctx, integ  # free the NVT context/GPU memory before building the NPT one (the State is independent)

    # --- NPT restraint ramp: barostat on, descending restraint weights; the box now relaxes to 1 bar. ---
    _prm2, system2 = make_system(cfg["topology"], md)
    add_position_restraint(system2, ref_ang, heavy)
    apply_prep_holds(system2, ref_ang, ml_atoms, md, np.asarray(box.value_in_unit(unit.angstrom)))
    system2.addForce(mm.MonteCarloBarostat(md["pressure_bar"] * unit.bar,
                                           md["temperature_K"] * unit.kelvin, 25))
    ctx2, integ2, _ = build_context(system2, md_dt, plat_name, prec, positions=heated.getPositions(),
                                    box=heated.getPeriodicBoxVectors(), device=dev, logger=logger)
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
