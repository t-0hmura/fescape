"""Shared OpenMM helpers for the MM endpoint-prep stages (minimize / equilibrate / release).

Full periodic solvent box, PME, nothing frozen. Equilibration uses HARMONIC POSITIONAL RESTRAINTS on the
solute heavy atoms (a CustomExternalForce tether with a tunable global force constant) — a restraint, not
freezing (mass stays nonzero, atoms still move). The OpenMM platform is selected CUDA->OpenCL->CPU with
the fallback wrapping Context creation (the old-driver PTX error fires there).
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

NM_PER_ANG = 0.1
KJ_PER_KCAL = 4.184
KPOS_KCALA2_TO_KJNM2 = KJ_PER_KCAL / (NM_PER_ANG ** 2)  # kcal/mol/Ang^2 -> kJ/mol/nm^2


def _omm():
    import openmm as mm
    import openmm.app as app
    from openmm import unit
    return mm, app, unit


def make_system(prmtop: str, md_cfg: dict, restrained: bool = False):
    """Build the MM System (PME). If restrained, also add a positional-restraint force (k off by default)."""
    mm, app, unit = _omm()
    prm = app.AmberPrmtopFile(prmtop)
    constraints = {"HBonds": app.HBonds, "AllBonds": app.AllBonds,
                   None: None, "None": None}.get(md_cfg.get("constraints", "HBonds"), app.HBonds)
    system = prm.createSystem(nonbondedMethod=app.PME,
                              nonbondedCutoff=md_cfg["nonbonded_cutoff_nm"] * unit.nanometer,
                              constraints=constraints, rigidWater=True)
    return prm, system


def solute_heavy_indices(topology) -> List[int]:
    """Non-solvent, non-ion, non-hydrogen atom indices (for equilibration restraints)."""
    solvent = {"WAT", "HOH", "Na+", "Cl-", "K+", "NA", "CL", "SOL"}
    out = []
    for atom in topology.atoms():
        resn = atom.residue.name.strip()
        if resn in solvent:
            continue
        if atom.element is not None and atom.element.symbol == "H":
            continue
        out.append(atom.index)
    return out


def add_position_restraint(system, ref_positions_ang: np.ndarray, atom_indices: List[int]):
    """Harmonic tether of `atom_indices` to ref positions; global parameter 'kpos' (kcal/mol/Ang^2)."""
    mm, app, unit = _omm()
    f = mm.CustomExternalForce("0.5*kpos*((x-x0)^2+(y-y0)^2+(z-z0)^2)")
    f.addGlobalParameter("kpos", 0.0)
    for p in ("x0", "y0", "z0"):
        f.addPerParticleParameter(p)
    ref_nm = np.asarray(ref_positions_ang, float) * NM_PER_ANG
    for i in atom_indices:
        f.addParticle(int(i), [float(ref_nm[i, 0]), float(ref_nm[i, 1]), float(ref_nm[i, 2])])
    system.addForce(f)
    return f


def build_context(system, md_cfg: dict, platform: str = "auto", precision: str = "fp64"):
    """Create a LangevinMiddle Context, trying CUDA->OpenCL->CPU (fallback wraps Context creation)."""
    mm, app, unit = _omm()
    prec = "double" if precision == "fp64" else "mixed"
    candidates = ["CUDA", "OpenCL", "CPU"] if platform == "auto" else [platform]
    props_for = {"CUDA": {"CudaPrecision": prec}, "OpenCL": {"OpenCLPrecision": prec}}
    last = None
    for name in candidates:
        try:
            plat = mm.Platform.getPlatformByName(name)
            integ = mm.LangevinMiddleIntegrator(md_cfg["temperature_K"] * unit.kelvin,
                                                md_cfg["friction_per_ps"] / unit.picosecond,
                                                md_cfg.get("timestep_fs", 2.0) * unit.femtoseconds)
            ctx = mm.Context(system, integ, plat, props_for.get(name, {}))
            return ctx, integ, name
        except Exception as exc:
            last = exc
            continue
    raise RuntimeError(f"no usable OpenMM platform from {candidates}; last error: {last}")


def set_positions(context, positions, box=None):
    mm, app, unit = _omm()
    context.setPositions(positions)
    if box is not None:
        context.setPeriodicBoxVectors(*box)


def save_rst7(context, prmtop: str, out_path: str) -> None:
    """Write current positions + box to an Amber rst7 via parmed."""
    from openmm import unit
    import parmed
    st = context.getState(getPositions=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    bv = context.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
    s = parmed.load_file(prmtop)
    s.coordinates = np.asarray(pos)
    s.box = [bv[0][0], bv[1][1], bv[2][2], 90.0, 90.0, 90.0]
    s.save(out_path, overwrite=True)
