"""fescout's own additive-mechanical-embedding ML/MM system builder (no openmm-ml dependency).

E_total = E_ML(ML region [+ link-H])  +  E_MM  +  E_ML-MM

- ``carve_mm_system`` returns E_MM + E_ML-MM: it removes the bonded terms INTERNAL to the ML set (keeping the
  boundary-crossing bond/angle/torsion terms — those are the bonded part of the ML-MM coupling) and excludes
  every ML-ML nonbonded pair (its LJ + Coulomb is supplied by the ML potential instead). This is a from-scratch
  reimplementation of the MM half of openmm-ml's ``MLPotential.createMixedSystem`` (which fescout dropped).
- ``build_ml_force`` returns an ``openmm.PythonForce`` that evaluates E_ML on the ML region (plus one
  link-H per ML-MM boundary bond) with the backend ASE calculator (mechanical embedding: the ML calc sees
  no external MM charges). It gets the FULL-system positions each step (an openmm.PythonForce callback
  receives every atom); for every covalent bond that crosses the ML/MM boundary it places a link-H that caps
  the ML frontier atom's dangling valence, and redistributes the link-H force back onto the two real atoms
  by the (exact, linear) scaled-position Jacobian. When the ML region is a whole molecule (no boundary bond)
  this reduces to the Phase-1 behaviour and is a drop-in match for the openmm-ml 'ase' path it replaces.

Link-H (the ML/MM link atom; "cap-H" is cluster-model terminology). Scaled placement (Morokuma/Dapprich):
for a boundary bond ML--MM the link-H sits at ``r_H = r_ML + g*(r_MM - r_ML)`` with the geometry-independent
``g = (CR(ML)+CR(H)) / (CR(ML)+CR(MM))`` (covalent radii). Because ``g`` is constant, ``r_H`` is LINEAR in
(r_ML, r_MM), so the force split is exact: ``F_ML += (1-g)*F_H`` and ``F_MM += g*F_H`` (net force conserved,
no sign flip). Each neutral link-H adds one electron to the ML subsystem, so ``engine.charge``/``spin`` here
describe the CAPPED subsystem (charge unchanged; an odd link count flips the electron-count parity).

Heavy imports (openmm, ase) are LOCAL so importing this module stays thin.
"""
from __future__ import annotations

from typing import List, Sequence, Tuple


def find_boundary_bonds(topology, ml_atoms) -> List[Tuple[int, int]]:
    """Every covalent bond crossing the ML/MM boundary, as ``(ml_atom_index, mm_atom_index)`` (0-based).

    A boundary bond is one whose two atoms straddle the ML set (exactly one endpoint in ``ml_atoms``). The
    ML endpoint is the link-H parent; the MM endpoint is the boundary partner whose position scales the
    link-H. Bonds fully inside or fully outside the ML set are not boundary bonds."""
    ml_set = set(int(a) for a in ml_atoms)
    pairs: List[Tuple[int, int]] = []
    for a1, a2 in topology.bonds():
        i, j = a1.index, a2.index
        in1, in2 = i in ml_set, j in ml_set
        if in1 == in2:
            continue  # both ML (internal) or both MM (external) — not a boundary bond
        pairs.append((i, j) if in1 else (j, i))
    return pairs


def _g_factor(z_ml: int, z_mm: int, z_link: int = 1) -> float:
    """Morokuma/Dapprich link-atom g-factor ``(CR(ML)+CR(link)) / (CR(ML)+CR(MM))`` (ASE covalent radii,
    Angstrom — units cancel). Constant per boundary bond, so it is computed once at build time."""
    from ase.data import covalent_radii
    return (covalent_radii[z_ml] + covalent_radii[z_link]) / (covalent_radii[z_ml] + covalent_radii[z_mm])


def _validate_charge_spin(numbers: Sequence[int], charge: int, multiplicity: int) -> None:
    """Raise if the CAPPED ML subsystem's electron count is inconsistent with its spin multiplicity.

    ``numbers`` are the atomic numbers of the ML atoms PLUS each link-H (Z=1). ``total = sum(Z) - charge``
    electrons must leave ``multiplicity-1`` unpaired (``total >= mult-1`` and same parity)."""
    total = int(sum(int(z) for z in numbers)) - int(charge)
    unpaired = int(multiplicity) - 1
    if total < unpaired or (total - unpaired) % 2:
        raise ValueError(
            f"ML region electron count inconsistent: sum_Z={int(sum(int(z) for z in numbers))}, "
            f"charge={charge}, total_electrons={total}, spin(multiplicity)={multiplicity}. Adjust "
            f"engine.charge or engine.spin so the electron count matches the spin state (e.g. spin: 2 for "
            f"an odd electron count). Each link-H added at an ML/MM boundary bond contributes one electron, "
            f"so an odd number of boundary bonds flips the parity vs. the bare ML region."
        )


def carve_mm_system(system, ml_atoms, remove_constraints: bool = True,
                    ml_cutoff=None, positions_ang=None):
    """Return a NEW System equal to E_MM + E_ML-MM (the input System is untouched).

    Must run on the pure-MM System BEFORE the ML ``PythonForce`` is added — XmlSerializer cannot serialize a
    PythonForce, and this uses an XML round-trip to genuinely delete the internal bonded terms (OpenMM's
    HarmonicBond/Angle/PeriodicTorsion forces expose no removeBond/Angle/Torsion).

    ``ml_cutoff`` (Angstrom) is the MLIP's RECEPTIVE FIELD — the distance beyond which the model provably
    returns zero interaction between two ML atoms (for MACE: ``r_max`` x message-passing layers). Only
    ML-ML pairs closer than this are excluded from MM, because only those are actually supplied by the ML
    potential; a more distant ML-ML pair is left to MM. Excluding *every* ML-ML pair (``ml_cutoff=None``,
    the openmm-ml behaviour) silently DELETES the interaction for pairs the MLIP never computes — harmless
    for a small compact region, but it loses ~20 % of pairs in a 500-atom active-site pocket and ~34 % in an
    850-atom one. ``positions_ang`` (N,3) is required to apply the criterion."""
    import xml.etree.ElementTree as ET

    import numpy as np
    import openmm as mm

    ml_set = set(int(a) for a in ml_atoms)

    def all_in_ml(term_atoms) -> bool:
        return all(a in ml_set for a in term_atoms)

    # (a) delete every bonded term whose atoms are ALL in the ML set; KEEP boundary-crossing terms (E_ML-MM).
    root = ET.fromstring(mm.XmlSerializer.serialize(system))
    for bonds in root.findall("./Forces/Force/Bonds"):
        for bond in bonds.findall("Bond"):
            if all_in_ml(int(bond.attrib[p]) for p in ("p1", "p2")):
                bonds.remove(bond)
    for angles in root.findall("./Forces/Force/Angles"):
        for angle in angles.findall("Angle"):
            if all_in_ml(int(angle.attrib[p]) for p in ("p1", "p2", "p3")):
                angles.remove(angle)
    for torsions in root.findall("./Forces/Force/Torsions"):
        for torsion in torsions.findall("Torsion"):
            # PeriodicTorsion/RBTorsion use p1..p4; CMAP uses a1..a4,b1..b4.
            labels = ("p1", "p2", "p3", "p4") if "p1" in torsion.attrib else \
                     ("a1", "a2", "a3", "a4", "b1", "b2", "b3", "b4")
            if all_in_ml(int(torsion.attrib[p]) for p in labels):
                torsions.remove(torsion)
    # (c) drop ML-internal constraints (an ML-internal H-bond constraint would fight the ML potential).
    if remove_constraints:
        for constraints in root.findall("./Constraints"):
            for constraint in constraints.findall("Constraint"):
                if all_in_ml(int(constraint.attrib[p]) for p in ("p1", "p2")):
                    constraints.remove(constraint)
    new_system = mm.XmlSerializer.deserialize(ET.tostring(root, encoding="unicode"))

    # (b) exclude the ML-ML nonbonded pairs the ML potential ACTUALLY supplies, so they are not double
    # counted with E_ML. (OpenMM keeps the PME reciprocal-space correction for excluded pairs, subtracting
    # the erf term at the particle charges.) A pair farther apart than the MLIP's receptive field is NOT
    # excluded: the model returns zero there, so MM must keep it or the interaction vanishes entirely.
    ml_list = list(int(a) for a in ml_atoms)
    pairs = [(ml_list[i], ml_list[j]) for i in range(len(ml_list)) for j in range(i)]
    if ml_cutoff is not None:
        if positions_ang is None:
            raise ValueError("carve_mm_system: ml_cutoff needs positions_ang to measure ML-ML distances")
        pos = np.asarray(positions_ang, dtype=float)
        idx = np.asarray(ml_list, dtype=int)
        d = np.linalg.norm(pos[idx][:, None, :] - pos[idx][None, :, :], axis=-1)
        keep = d <= float(ml_cutoff)
        pairs = [(ml_list[i], ml_list[j]) for i in range(len(ml_list)) for j in range(i) if keep[i, j]]
    for force in new_system.getForces():
        if isinstance(force, mm.NonbondedForce):
            for a1, a2 in pairs:
                force.addException(a1, a2, 0.0, 1.0, 0.0, True)   # replace an existing exception
        elif isinstance(force, mm.CustomNonbondedForce):
            existing = set(tuple(force.getExclusionParticles(k)) for k in range(force.getNumExclusions()))
            for a1, a2 in pairs:
                if (a1, a2) not in existing and (a2, a1) not in existing:
                    force.addExclusion(a1, a2)
    return new_system


def build_ml_force(topology, ml_atoms, calc, charge: int = 0, spin: int = 1):
    """An ``openmm.PythonForce`` that computes E_ML on the ML region (+ link-H) with the backend ASE ``calc``.

    Mechanical embedding: the ML calc sees only the ML atoms + link-H (no external MM point charges). Units
    mirror openmm-ml's ASE path (eV -> kJ/mol, eV/A -> kJ/mol/nm). For every covalent bond crossing the
    ML/MM boundary a link-H caps the ML frontier atom; the ML calc runs on ``[ML atoms..., link-H...]`` and
    each link-H force is redistributed to the two real atoms it interpolates by the scaled Jacobian
    ``F_ML += (1-g)*F_H``, ``F_MM += g*F_H`` (exact — ``r_H`` is linear in the two positions). With no
    boundary bond this is the plain whole-molecule ML region."""
    import warnings

    import ase.units
    import numpy as np
    import openmm as mm
    from ase import Atoms
    from openmm import unit

    ml_idx = [int(a) for a in ml_atoms]
    by_index = {a.index: a for a in topology.atoms()}
    # The ML calc runs on REAL atoms only. A 4-point-water virtual site (OPC EPW, element None) in the ML
    # region is a massless MM point-charge construct, not an atom the MLIP knows — drop it from the calc. It
    # stays in ml_atoms for carve_mm_system (so its ML-ML nonbonded is still excluded) and simply gets zero
    # ML force here; OpenMM's virtual-site machinery already ties its position/force to the real O/H.
    real_ml_idx = [i for i in ml_idx if by_index[i].element is not None]
    if len(real_ml_idx) < len(ml_idx):
        warnings.warn(f"{len(ml_idx) - len(real_ml_idx)} ML-region particle(s) are virtual sites (e.g. OPC "
                      f"water EPW); they are excluded from the ML potential (kept as MM point charges).",
                      stacklevel=2)
    ml_numbers = [by_index[i].element.atomic_number for i in real_ml_idx]
    pbc = topology.getPeriodicBoxVectors() is not None

    # link-H, one per ML/MM boundary bond: parent ML atom (ml_i), boundary MM atom (mm_i), and the constant
    # g-factor placing r_H = r_ML + g*(r_MM - r_ML). g is geometry-independent -> the force split is exact.
    links = find_boundary_bonds(topology, ml_atoms)
    link_ml_i = np.asarray([ml for ml, _ in links], dtype=int)
    link_mm_i = np.asarray([mm_ for _, mm_ in links], dtype=int)
    link_g = np.asarray(
        [_g_factor(by_index[ml].element.atomic_number, by_index[mm_].element.atomic_number)
         for ml, mm_ in links],
        dtype=float,
    )
    n_ml, n_link = len(real_ml_idx), len(links)

    # engine.charge/spin describe the CAPPED subsystem (ML atoms + link-H, each Z=1): validate its parity.
    capped_numbers = ml_numbers + [1] * n_link
    _validate_charge_spin(capped_numbers, charge, spin)

    ase_atoms = Atoms(numbers=capped_numbers, pbc=pbc, calculator=calc)
    ase_atoms.info["charge"] = int(charge)
    ase_atoms.info["spin"] = int(spin)                                # multiplicity 2S+1 (singlet = 1)
    idx = np.asarray(real_ml_idx, dtype=int)
    E_SCALE = 1.0 / (ase.units.kJ / ase.units.mol)                    # eV     -> kJ/mol
    F_SCALE = 10.0 / (ase.units.kJ / ase.units.mol)                   # eV/Ang -> kJ/mol/nm
    positions = np.empty((n_ml + n_link, 3), dtype=float)

    def compute(state):
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        positions[:n_ml] = pos[idx]
        if n_link:
            r_ml = pos[link_ml_i]
            vec = pos[link_mm_i] - r_ml
            R = np.linalg.norm(vec, axis=1)
            if np.any(R < 1e-6):
                k = int(np.argmin(R))
                raise ValueError(
                    f"Degenerate ML/MM boundary bond |r(MM={link_mm_i[k]}) - r(ML={link_ml_i[k]})| "
                    f"= {R[k]:.3e} A: the link-H parent and its boundary MM atom share a position."
                )
            if np.any(R > 3.0):
                k = int(np.argmax(R))
                warnings.warn(
                    f"ML/MM boundary bond ML={link_ml_i[k]}--MM={link_mm_i[k]} is {R[k]:.2f} A long — a "
                    f"covalent bond should be < ~2 A. The ML region may straddle a periodic image; the "
                    f"link-H placement assumes ML and its boundary MM atoms are in the same image.",
                    stacklevel=2,
                )
            positions[n_ml:] = r_ml + link_g[:, None] * vec
        ase_atoms.set_positions(positions)
        if pbc:
            ase_atoms.set_cell(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom))
        energy = float(ase_atoms.get_potential_energy(apply_constraint=False)) * E_SCALE
        f = np.asarray(ase_atoms.get_forces(apply_constraint=False), dtype=float)  # eV/Ang, (n_ml+n_link, 3)
        forces = np.zeros((pos.shape[0], 3), dtype=float)
        forces[idx] = f[:n_ml]                                        # ML atoms' own force
        for k in range(n_link):                                      # redistribute each link-H force
            f_h = f[n_ml + k]
            forces[link_ml_i[k]] += (1.0 - link_g[k]) * f_h
            forces[link_mm_i[k]] += link_g[k] * f_h
        return energy, (forces * F_SCALE).astype(np.float32)

    force = mm.PythonForce(compute)
    force.setUsesPeriodicBoundaryConditions(pbc)
    return force


def build_oniom_force(topology, ml_atoms, calc, prmtop_path, charge: int = 0, spin: int = 1):
    """Subtractive-ONIOM ``openmm.PythonForce``: ``E_ML^model - E_MM^model`` on the ML region (link-H caps
    the ML calc only). Used ON TOP OF THE FULL, UNCARVED periodic MM system, so

        E_total = E_MM^full,PBC  +  [ E_ML^model(ML+link-H, vacuum) - E_MM^model(ML-only, NoCutoff) ]

    The ML-internal MM (bonded + nonbonded) is removed at the VACUUM (NoCutoff) level and replaced by the ML
    potential, while the ML-MM, cross-region ML-ML, and ML periodic-IMAGE interactions all stay at MM level
    inside ``E_MM^full`` (the vacuum model has no periodic images to subtract). So the MLIP never computes a
    periodic image, and there is NO ``carve_mm_system`` — the full MM is a plain fast PME system with no
    O(N^2) exceptions. ``E_MM^model`` is the ML atoms only (matching Amber params, no link-H — the link-H
    lives purely in the ML high level, exactly as mlmm_toolkit's MLMMCore does)."""
    import warnings

    import ase.units
    import numpy as np
    import openmm as mm
    import parmed
    from ase import Atoms
    from openmm import unit

    NM_PER_ANG = 0.1
    ml_idx = [int(a) for a in ml_atoms]
    by_index = {a.index: a for a in topology.atoms()}
    real_ml_idx = [i for i in ml_idx if by_index[i].element is not None]
    if len(real_ml_idx) < len(ml_idx):
        warnings.warn(f"{len(ml_idx) - len(real_ml_idx)} ML-region particle(s) are virtual sites; excluded "
                      f"from the ML potential (kept as MM point charges in E_MM^full).", stacklevel=2)
    ml_numbers = [by_index[i].element.atomic_number for i in real_ml_idx]
    pbc = topology.getPeriodicBoxVectors() is not None

    links = find_boundary_bonds(topology, ml_atoms)
    link_ml_i = np.asarray([ml for ml, _ in links], dtype=int)
    link_mm_i = np.asarray([mm_ for _, mm_ in links], dtype=int)
    link_g = np.asarray([_g_factor(by_index[ml].element.atomic_number, by_index[mm_].element.atomic_number)
                         for ml, mm_ in links], dtype=float)
    n_ml, n_link = len(real_ml_idx), len(links)

    _validate_charge_spin(ml_numbers + [1] * n_link, charge, spin)

    # --- E_ML^model: ML potential on the capped fragment (ML atoms + link-H), in vacuum ---
    ase_atoms = Atoms(numbers=ml_numbers + [1] * n_link, pbc=pbc, calculator=calc)
    ase_atoms.info["charge"] = int(charge)
    ase_atoms.info["spin"] = int(spin)

    # --- E_MM^model: the ML atoms only, NoCutoff, with the SAME Amber parameters (parmed slice) ---
    mparm = parmed.load_file(prmtop_path)
    model_struct = mparm[real_ml_idx]                      # matching bonded/nonbonded params for the ML atoms
    model_sys = model_struct.createSystem(nonbondedMethod=mm_app_nocutoff(), constraints=None, rigidWater=False)
    _model_plat = _first_platform(mm, ("CPU", "Reference"))   # optimized CPU for the small model MM
    model_ctx = mm.Context(model_sys, mm.VerletIntegrator(1.0 * unit.femtoseconds), _model_plat)

    idx = np.asarray(real_ml_idx, dtype=int)
    E_SCALE = 1.0 / (ase.units.kJ / ase.units.mol)
    F_SCALE = 10.0 / (ase.units.kJ / ase.units.mol)
    positions = np.empty((n_ml + n_link, 3), dtype=float)

    def compute(state):
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        positions[:n_ml] = pos[idx]
        if n_link:
            r_ml = pos[link_ml_i]
            vec = pos[link_mm_i] - r_ml
            R = np.linalg.norm(vec, axis=1)
            if np.any(R < 1e-6):
                k = int(np.argmin(R))
                raise ValueError(f"Degenerate ML/MM boundary bond ML={link_ml_i[k]}--MM={link_mm_i[k]}: "
                                 f"{R[k]:.3e} A")
            positions[n_ml:] = r_ml + link_g[:, None] * vec
        ase_atoms.set_positions(positions)
        if pbc:
            ase_atoms.set_cell(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom))
        # E_ML^model (eV -> kJ/mol) on ML + link-H
        e_ml = float(ase_atoms.get_potential_energy(apply_constraint=False)) * E_SCALE
        f_ml = np.asarray(ase_atoms.get_forces(apply_constraint=False), dtype=float) * F_SCALE  # kJ/mol/nm
        # E_MM^model (already kJ/mol, kJ/mol/nm) on the ML atoms only
        model_ctx.setPositions(pos[idx] * NM_PER_ANG)
        mst = model_ctx.getState(getEnergy=True, getForces=True)
        e_mm = mst.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        f_mm = np.asarray(mst.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))

        energy = e_ml - e_mm
        forces = np.zeros((pos.shape[0], 3), dtype=float)
        forces[idx] = f_ml[:n_ml] - f_mm                  # ML real atoms: F_ML - F_MM(model)
        for k in range(n_link):                           # link-H force (ML only) via the scaled Jacobian
            f_h = f_ml[n_ml + k]
            forces[link_ml_i[k]] += (1.0 - link_g[k]) * f_h
            forces[link_mm_i[k]] += link_g[k] * f_h
        return energy, forces.astype(np.float32)

    force = mm.PythonForce(compute)
    force.setUsesPeriodicBoundaryConditions(pbc)
    return force


def mm_app_nocutoff():
    import openmm.app as app
    return app.NoCutoff


def _first_platform(mm, names):
    """Return the first available OpenMM Platform among ``names`` (falls back to the last).

    The subtractive-ONIOM ``E_MM^model`` runs on a tiny ML-only system, so the optimized CPU platform is
    both fast and exact; Reference is the always-present fallback. The choice never affects correctness
    (both are double-precision exact) — only per-step speed."""
    last = None
    for name in names:
        try:
            return mm.Platform.getPlatformByName(name)
        except Exception:
            last = name
    return mm.Platform.getPlatformByName(last)
