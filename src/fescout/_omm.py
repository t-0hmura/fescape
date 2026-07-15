"""Shared OpenMM helpers for the MM endpoint-prep stages (minimize / equilibrate / release).

Full periodic solvent box, PME, nothing frozen. Equilibration uses HARMONIC POSITIONAL RESTRAINTS on the
solute heavy atoms (a CustomExternalForce tether with a tunable global force constant) — a restraint, not
freezing (mass stays nonzero, atoms still move). The OpenMM platform is selected CUDA->OpenCL->CPU with
the fallback wrapping Context creation (the old-driver PTX error fires there).
"""
from __future__ import annotations

import os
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


def make_system(prmtop: str, md_cfg: dict):
    """Build the MM System (PME) from an AMBER prmtop. Callers add restraint/barostat forces as needed."""
    mm, app, unit = _omm()
    prm = app.AmberPrmtopFile(prmtop)
    cmap = {"HBonds": app.HBonds, "AllBonds": app.AllBonds, None: None, "None": None}
    ckey = md_cfg.get("constraints", "HBonds")
    if ckey not in cmap:
        raise ValueError(f"unknown md.constraints {ckey!r}; use 'HBonds', 'AllBonds', or 'None'")
    constraints = cmap[ckey]
    system = prm.createSystem(nonbondedMethod=app.PME,
                              nonbondedCutoff=md_cfg["nonbonded_cutoff_nm"] * unit.nanometer,
                              constraints=constraints, rigidWater=True)
    return prm, system


def input_box(inp):
    """Periodic box vectors from an AmberInpcrdFile (.boxVectors) or a PDBFile (topology box). None if absent.

    PME needs a periodic box; an MD-ready input must carry one. AmberInpcrdFile exposes ``.boxVectors`` while
    PDBFile carries the box on its topology (from CRYST1) — normalize both here."""
    box = getattr(inp, "boxVectors", None)
    if box is None and hasattr(inp, "topology"):
        box = inp.topology.getPeriodicBoxVectors()
    return box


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
    """Harmonic tether of `atom_indices` to ref positions. The global parameter 'kpos' is in OpenMM
    units (kJ/mol/nm^2); callers convert from kcal/mol/Ang^2 via KPOS_KCALA2_TO_KJNM2 before setting it."""
    mm, app, unit = _omm()
    # periodicdistance so a restrained atom that crosses a periodic-image boundary in the NPT box is not
    # evaluated as ~one box length away (a huge spurious force); a plain (x-x0)^2 would do exactly that.
    f = mm.CustomExternalForce("0.5*kpos*periodicdistance(x,y,z,x0,y0,z0)^2")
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
    if precision not in ("fp64", "fp32", "mixed"):
        raise ValueError(f"unknown engine.precision {precision!r}; use 'fp64', 'fp32', or 'mixed'")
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


def _box_from_vectors(bv: np.ndarray) -> List[float]:
    """[a, b, c, alpha, beta, gamma] (Angstrom / degrees) from a 3x3 box-vector matrix.

    Derives the angles from the vectors rather than assuming 90 degrees, so triclinic and
    truncated-octahedron boxes (Amber's default solvation box, angles ~109.47 deg) round-trip correctly."""
    a, b, c = np.asarray(bv[0]), np.asarray(bv[1]), np.asarray(bv[2])
    la, lb, lc = float(np.linalg.norm(a)), float(np.linalg.norm(b)), float(np.linalg.norm(c))
    alpha = float(np.degrees(np.arccos(np.dot(b, c) / (lb * lc))))
    beta = float(np.degrees(np.arccos(np.dot(a, c) / (la * lc))))
    gamma = float(np.degrees(np.arccos(np.dot(a, b) / (la * lb))))
    return [la, lb, lc, alpha, beta, gamma]


def save_rst7(context, prmtop: str, out_path: str) -> None:
    """Write current positions + box to an Amber rst7 via parmed (triclinic-safe box)."""
    from openmm import unit
    import parmed
    st = context.getState(getPositions=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    bv = context.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
    s = parmed.load_file(prmtop)
    s.coordinates = np.asarray(pos)
    s.box = _box_from_vectors(np.asarray(bv))
    # atomic: write a temp then rename, so an interrupt (SIGINT) can never leave a half-written rst7
    # that the existence-only stage sentinel would accept as complete.
    tmp = f"{out_path}.tmp"
    s.save(tmp, format="rst7", overwrite=True)
    os.replace(tmp, out_path)
