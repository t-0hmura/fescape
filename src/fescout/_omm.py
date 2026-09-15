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
    # MM prep is PURE MM — no bond is made or broken here and the reactive region is frozen outright, so
    # SHAKE + SETTLE are legitimate and buy a 2 fs timestep. The ML/MM production engine is the opposite
    # case and defaults to no constraints at all (see engine_defaults.ENGINE_KW).
    system = prm.createSystem(nonbondedMethod=app.PME,
                              nonbondedCutoff=md_cfg["nonbonded_cutoff_nm"] * unit.nanometer,
                              constraints=constraints,
                              rigidWater=bool(md_cfg.get("rigid_water", True)))
    return prm, system


def input_box(inp):
    """Periodic box vectors from an AmberInpcrdFile (.boxVectors) or a PDBFile (topology box). None if absent.

    PME needs a periodic box; an MD-ready input must carry one. AmberInpcrdFile exposes ``.boxVectors`` while
    PDBFile carries the box on its topology (from CRYST1) — normalize both here."""
    box = getattr(inp, "boxVectors", None)
    if box is None and hasattr(inp, "topology"):
        box = inp.topology.getPeriodicBoxVectors()
    return box


def make_input_whole(inp, topology):
    """Repair wrapped bonded molecules before ordinary MM bonded evaluation."""
    from openmm import unit
    from .geometry import whole_molecules
    box = input_box(inp)
    if box is not None:
        pos = np.asarray(inp.positions.value_in_unit(unit.angstrom), float)
        bonds = [(a.index, b.index) for a, b in topology.bonds()]
        xyz = whole_molecules(pos, bonds, np.asarray(box.value_in_unit(unit.angstrom), float))
        inp.positions = xyz * unit.angstrom
    return inp


def solute_heavy_indices(topology) -> List[int]:
    """Non-solvent, non-ion, non-hydrogen atom indices (for equilibration restraints).

    Uses the canonical WATER/ION tables (case-insensitive) rather than a short hand-rolled set, so an
    OPC/SPC/TIP-named water or a listed ion is NOT tethered as if it were solute — a stale short list left
    bulk solvent restrained and suppressed its relaxation. Virtual sites (element None) are excluded too."""
    from .resdata import WATER, ION
    solvent = {n.upper() for n in WATER} | {n.upper() for n in ION}
    out = []
    for atom in topology.atoms():
        resn = atom.residue.name.strip().upper()
        if resn in solvent:
            continue
        if atom.element is None or atom.element.symbol == "H":     # skip hydrogens AND virtual sites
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


def add_ml_restraint(system, ref_positions_ang: np.ndarray, ml_atoms: List[int], k_kcal: float):
    """Constant positional restraint that HOLDS the reactive region (``ml_atoms``) at its input geometry
    through the whole MM prep. The MM force field cannot represent a reactant's non-equilibrium bonding
    (a not-yet-formed bond sits at the MM equilibrium length), so without this the reactive geometry
    collapses toward the MM minimum during minimize/release; restraining it lets only the solvent relax.
    Uses its own always-on ``kml`` global parameter (independent of the equilibration ``kpos`` ramp)."""
    if k_kcal <= 0 or not ml_atoms:
        return None
    mm, app, unit = _omm()
    f = mm.CustomExternalForce("0.5*kml*periodicdistance(x,y,z,x0,y0,z0)^2")
    f.addGlobalParameter("kml", k_kcal * KPOS_KCALA2_TO_KJNM2)
    for p in ("x0", "y0", "z0"):
        f.addPerParticleParameter(p)
    ref_nm = np.asarray(ref_positions_ang, float) * NM_PER_ANG
    for i in ml_atoms:
        f.addParticle(int(i), [float(ref_nm[i, 0]), float(ref_nm[i, 1]), float(ref_nm[i, 2])])
    system.addForce(f)
    return f


def add_distance_restraints(system, ref_positions_ang: np.ndarray, restraints, box_ang=None):
    """Optional harmonic distance restraints during MM prep (hold a forming/breaking bond at a value).
    Each entry: ``{atoms: [i, j], k: <kcal/mol/Ang^2>, r0: <Ang, optional>}``; when ``r0`` is omitted it
    is taken from THIS endpoint's input geometry, so the reactant holds its distance and the product holds
    its own — no per-endpoint editing needed."""
    if not restraints:
        return None
    mm, app, unit = _omm()
    ref = np.asarray(ref_positions_ang, float)
    f = mm.CustomBondForce("0.5*k*(r-r0)^2")
    periodic = system.usesPeriodicBoundaryConditions()
    f.setUsesPeriodicBoundaryConditions(periodic)
    if periodic and box_ang is None:
        box_ang = np.asarray(system.getDefaultPeriodicBoxVectors().value_in_unit(unit.angstrom))
    from .geometry import minimum_image
    f.addPerBondParameter("k")
    f.addPerBondParameter("r0")
    for rr in restraints:
        i, j = int(rr["atoms"][0]), int(rr["atoms"][1])
        r0_ang = float(rr["r0"]) if rr.get("r0") is not None else float(np.linalg.norm(minimum_image(ref[i] - ref[j], box_ang)))
        k_kjnm2 = float(rr.get("k", 20.0)) * KPOS_KCALA2_TO_KJNM2
        f.addBond(i, j, [k_kjnm2, r0_ang * NM_PER_ANG])
    system.addForce(f)
    return f


def apply_prep_holds(system, ref_positions_ang, ml_atoms, md_cfg: dict, box_ang=None):
    """Hold the reactive region during MM prep so only the solvent/environment relaxes. Default = FREEZE
    the ml_region (particle mass 0): the reactant's not-yet-formed bond sits at the MM equilibrium length,
    and the MM bonded force (~hundreds of kcal/mol/Ang^2) overpowers any soft restraint, so freezing is the
    only thing that actually holds the reactive geometry. Set ``md.freeze_ml_region: false`` for a soft
    positional restraint (``md.ml_restraint_k``) instead. Optional ``md.restraints`` distance restraints are
    always applied. MM PREP ONLY — the FES production never freezes anything."""
    ml_atoms = [int(a) for a in (ml_atoms or [])]
    if md_cfg.get("freeze_ml_region", True):
        for i in ml_atoms:
            system.setParticleMass(i, 0.0)
    else:
        add_ml_restraint(system, ref_positions_ang, ml_atoms, float(md_cfg.get("ml_restraint_k", 10.0)))
    add_distance_restraints(system, ref_positions_ang, md_cfg.get("restraints"), box_ang)


def select_platform(system, make_integrator, *, candidates, precision, positions=None, box=None,
                    logger=None):
    """Create a Context on the first usable platform, PROBING one force evaluation so a lazy first-execution
    kernel error also falls back.

    OpenMM compiles/loads its CUDA kernel modules on the FIRST force evaluation, not at Context creation, so
    on a GPU whose driver is older than the installed CUDA toolkit
    ``CUDA_ERROR_UNSUPPORTED_PTX_VERSION`` fires at the first minimize / integrator.step, AFTER a
    creation-only loop has already committed to CUDA — which crashes the run instead of falling back. The
    ``getState(getEnergy=True)`` probe here forces that kernel load + one force eval inside the ``try``, so
    the error triggers the same fallback to the next platform. All of a platform's kernel modules share one
    nvrtc PTX ISA version, so an energy probe is representative of the integrator/constraint kernels too.

    The probe MUST run on the run's real starting geometry: pass ``positions`` (and ``box`` for a PME
    system). A probe on default all-zero coordinates would collapse an ML region onto the origin and fail
    the MLIP forward pass for a reason unrelated to the OpenMM platform (a false fallback). ``getState`` is a
    pure read (non-perturbing) and synchronizes, so an async CUDA launch error surfaces in the probe.
    ``make_integrator`` returns a FRESH integrator per attempt (an integrator binds to one Context)."""
    mm, app, unit = _omm()
    worker_device = os.environ.get("FESCOUT_OPENMM_DEVICE_INDEX")
    last = None
    for name in candidates:
        ctx = integ = None
        try:
            plat = mm.Platform.getPlatformByName(name)
            integ = make_integrator()
            ctx = mm.Context(system, integ, plat,
                             _platform_properties(name, precision, worker_device))
            if positions is not None:
                ctx.setPositions(positions)
            if box is not None:
                ctx.setPeriodicBoxVectors(*box)
            ctx.computeVirtualSites()
            ctx.getState(getEnergy=True)   # PROBE: forces kernel-module load + one force eval on real coords
            return ctx, integ, name
        except Exception as exc:
            last = exc
            if logger:
                logger(f"[platform] {name} unusable ({type(exc).__name__}: {exc}); trying next")
            del ctx, integ
            continue
    raise RuntimeError(f"no usable OpenMM platform from {candidates}; last error: {last}")


def _platform_properties(name: str, precision: str, worker_device=None) -> dict:
    """OpenMM Context properties, including worker pinning for CUDA and OpenCL.

    A window worker exposes one physical GPU through CUDA_VISIBLE_DEVICES. Both CUDA and NVIDIA OpenCL
    then enumerate that selected GPU as logical device 0.
    """
    if name == "CUDA":
        props = {"CudaPrecision": precision}
        if worker_device is not None:
            props["CudaDeviceIndex"] = "0"
        return props
    if name == "OpenCL":
        props = {"OpenCLPrecision": precision}
        if worker_device is not None:
            props["OpenCLDeviceIndex"] = str(worker_device)
        return props
    return {}


def build_context(system, md_cfg: dict, platform: str = "auto", md_precision: str = "double",
                  positions=None, box=None, device: str = "auto", logger=None):
    """Create a LangevinMiddle Context on the first usable platform (CUDA->OpenCL->CPU), probing a force
    eval so a first-execution PTX/kernel error also falls back (see ``select_platform``). Pass ``positions``
    (+ ``box`` for PME) so the probe runs on the real geometry.

    ``md_precision`` is the OpenMM PLATFORM precision ('double' | 'mixed' | 'single'), resolved from
    ``engine.md_precision`` — separate from the MLIP model precision (``engine.precision``). ``device: cpu``
    forces the CPU platform (a no-GPU box, or a forced-CPU test), mirroring the ML/MM engine."""
    mm, app, unit = _omm()
    if md_precision not in ("double", "mixed", "single"):
        raise ValueError(f"unknown md_precision {md_precision!r}; use 'double', 'mixed', or 'single'")
    if str(device).lower() == "cpu":
        candidates = ["CPU"]
    elif platform != "auto":
        candidates = [platform]
    else:
        candidates = ["CUDA", "OpenCL", "CPU"]

    def make_integrator():
        return mm.LangevinMiddleIntegrator(md_cfg["temperature_K"] * unit.kelvin,
                                           md_cfg["friction_per_ps"] / unit.picosecond,
                                           md_cfg.get("timestep_fs", 2.0) * unit.femtoseconds)

    return select_platform(system, make_integrator, candidates=candidates, precision=md_precision,
                           positions=positions, box=box, logger=logger)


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
    _ac = lambda x: float(np.degrees(np.arccos(np.clip(x, -1.0, 1.0))))  # clip: fp roundoff can push |cos|>1 -> NaN
    alpha = _ac(np.dot(b, c) / (lb * lc))
    beta = _ac(np.dot(a, c) / (la * lc))
    gamma = _ac(np.dot(a, b) / (la * lb))
    return [la, lb, lc, alpha, beta, gamma]


def save_rst7(context, prmtop: str, out_path: str) -> None:
    """Write current positions + box to an Amber rst7 via parmed (triclinic-safe box)."""
    from openmm import unit
    import parmed
    st = context.getState(getPositions=True)
    pos = st.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    if not np.isfinite(np.asarray(pos)).all():
        # A NaN'd MD would otherwise be written and pass the existence-only stage sentinel, silently
        # corrupting the resumable pipeline (garbage FES downstream). Fail here with the likely cause.
        raise ValueError(
            f"non-finite coordinates when writing {out_path}: the MD produced NaN/Inf. Most common cause is "
            f"a raw (never-equilibrated) input box, or too-aggressive equilibration. Pre-equilibrate the box "
            f"(minimize -> gentle temperature ramp -> NPT) before handing it to fescout."
        )
    bv = context.getState().getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
    s = parmed.load_file(prmtop)
    s.coordinates = np.asarray(pos)
    s.box = _box_from_vectors(np.asarray(bv))
    # atomic: write a temp then rename, so an interrupt (SIGINT) can never leave a half-written rst7
    # that the existence-only stage sentinel would accept as complete.
    tmp = f"{out_path}.tmp"
    s.save(tmp, format="rst7", overwrite=True)
    os.replace(tmp, out_path)
