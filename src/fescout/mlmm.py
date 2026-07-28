"""FEScout's mechanical-embedding ML/MM system builders (no openmm-ml dependency).

E_total = E_ML(ML region [+ link-H])  +  E_MM  +  E_ML-MM

- ``carve_mm_system`` returns the bounded MM residual after analytically cancelling the model-internal MM
  terms. It removes bonded terms INTERNAL to the ML set (keeping boundary-crossing terms) and excludes every
  primary-image ML-ML nonbonded pair while retaining ML-MM and ML periodic-image interactions at MM level.
  This is both the additive mechanical-embedding MM half and a numerically stable realization of subtractive
  ONIOM: the individually singular full-MM/model-MM terms never enter OpenMM's fixed-point force buffer.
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


def carve_mm_system(system, ml_atoms, remove_constraints: bool = True):
    """Return a NEW System containing the bounded MM residual (the input System is untouched).

    Must run on the pure-MM System BEFORE the ML ``PythonForce`` is added — XmlSerializer cannot serialize a
    PythonForce, and this uses an XML round-trip to genuinely delete the internal bonded terms (OpenMM's
    HarmonicBond/Angle/PeriodicTorsion forces expose no removeBond/Angle/Torsion).

    Every ML-ML pair is excluded independent of the starting geometry. A fixed pair set selected from initial
    distances is not a valid MD Hamiltonian: a moving pair would become double counted or omitted when it
    crosses that classification. For periodic local MLIPs, OpenMM's periodic exception treatment removes the
    primary-image interaction but leaves the conventional-MM approximation to ML periodic-image electrostatics.
    This mirrors OpenMM-ML's ``mechanical`` embedding with ``mlLongRange=False``.

    The same System is the symbolic value of ``MM(real,PBC)-MM(model,NoCutoff)`` when the model cluster is
    kept in one periodic image and both calculations use the same real-atom parameters. It therefore avoids
    materializing the two large cancelling force components separately."""
    import xml.etree.ElementTree as ET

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

    # (b) exclude every primary-image ML-ML nonbonded pair.  This is a TOPOLOGICAL partition and therefore
    # remains fixed throughout MD.  With PME, periodic exceptions retain the interactions with other images,
    # which belong to the real-system residual because the vacuum model calculation has no periodic images.
    ml_list = list(int(a) for a in ml_atoms)
    pairs = [(ml_list[i], ml_list[j]) for i in range(len(ml_list)) for j in range(i)]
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


def build_ml_force(topology, ml_atoms, calc, charge: int = 0, spin: int = 1, diagnostics=None):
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

    # The high-level model is the isolated capped cluster.  The residual MM System owns all ML-MM and
    # periodic-image interactions, so giving the MLIP the real cell would add a second periodic contribution.
    ase_atoms = Atoms(numbers=capped_numbers, pbc=False, calculator=calc)
    ase_atoms.info["charge"] = int(charge)
    ase_atoms.info["spin"] = int(spin)                                # multiplicity 2S+1 (singlet = 1)
    idx = np.asarray(real_ml_idx, dtype=int)
    particle_labels = {
        i: f"{by_index[i].residue.name}{by_index[i].residue.id}/{by_index[i].name}"
        for i in real_ml_idx
    }
    E_SCALE = 1.0 / (ase.units.kJ / ase.units.mol)                    # eV     -> kJ/mol
    F_SCALE = 10.0 / (ase.units.kJ / ase.units.mol)                   # eV/Ang -> kJ/mol/nm
    positions = np.empty((n_ml + n_link, 3), dtype=float)
    evaluation = 0

    def compute(state):
        nonlocal evaluation
        evaluation += 1
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        if not np.all(np.isfinite(pos)):
            bad = np.argwhere(~np.isfinite(pos))[:8].tolist()
            raise FloatingPointError(
                f"ML/MM evaluation {evaluation}: input positions contain NaN/Inf at [particle,xyz] {bad}"
            )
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
        energy = float(ase_atoms.get_potential_energy(apply_constraint=False)) * E_SCALE
        _require_finite_component("E_ML energy", energy, evaluation)
        f = np.asarray(ase_atoms.get_forces(apply_constraint=False), dtype=float)  # eV/Ang, (n_ml+n_link, 3)
        if f.shape != (n_ml + n_link, 3):
            raise ValueError(
                f"ML/MM evaluation {evaluation}: E_ML force shape {f.shape}, expected "
                f"{(n_ml + n_link, 3)}"
            )
        _require_finite_component("E_ML forces", f, evaluation)
        forces = np.zeros((pos.shape[0], 3), dtype=float)
        forces[idx] = f[:n_ml]                                        # ML atoms' own force
        for k in range(n_link):                                      # redistribute each link-H force
            f_h = f[n_ml + k]
            forces[link_ml_i[k]] += (1.0 - link_g[k]) * f_h
            forces[link_mm_i[k]] += link_g[k] * f_h
        forces *= F_SCALE
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(
                mode="symbolic",
                evaluation=evaluation,
                e_ml_kjmol=float(energy),
                model_positions_ang=positions.copy(),
                f_ml_kjmol_nm=f * F_SCALE,
                correction_forces_kjmol_nm=forces.copy(),
                real_ml_indices=idx.copy(),
                link_ml_indices=link_ml_i.copy(),
                link_mm_indices=link_mm_i.copy(),
                link_g=link_g.copy(),
            )
        _require_finite_component("ML/MM correction forces", forces, evaluation)
        _require_openmm_force_range(
            "ML/MM correction forces", forces, evaluation, particle_labels=particle_labels)
        return energy, forces

    force = mm.PythonForce(compute)
    force.setName("FEScout ML correction")
    force.setForceGroup(31)
    force.setUsesPeriodicBoundaryConditions(False)
    return force


def build_oniom_force(topology, ml_atoms, calc, prmtop_path, charge: int = 0, spin: int = 1,
                      diagnostics=None):
    """Reference/debug literal ONIOM correction ``E_ML^model - E_MM^model``.

    Add this force to the full, uncarved MM System to evaluate the literal expression

        E_total = E_MM^full,PBC  +  [ E_ML^model(ML+link-H, vacuum) - E_MM^model(ML-only, NoCutoff) ]

    This deliberately materializes the two cancelling MM terms and is therefore an oracle, not the production
    GPU path: a singular full/model MM component can overflow OpenMM's fixed-point force buffer before the
    sum is formed. Production ``method: oniom`` uses ``carve_mm_system`` plus ``build_ml_force`` to cancel
    the identical model-internal MM terms while constructing the System. ``E_MM^model`` contains the real ML
    atoms only (same Amber parameters, no link-H); link-H belongs only to the capped high-level model."""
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
    links = find_boundary_bonds(topology, ml_atoms)
    link_ml_i = np.asarray([ml for ml, _ in links], dtype=int)
    link_mm_i = np.asarray([mm_ for _, mm_ in links], dtype=int)
    link_g = np.asarray([_g_factor(by_index[ml].element.atomic_number, by_index[mm_].element.atomic_number)
                         for ml, mm_ in links], dtype=float)
    n_ml, n_link = len(real_ml_idx), len(links)

    _validate_charge_spin(ml_numbers + [1] * n_link, charge, spin)

    # --- E_ML^model: ML potential on the capped fragment (ML atoms + link-H), in vacuum ---
    # Deliberately no cell/PBC: E_MM^full already owns every periodic-image interaction. Giving the MLIP
    # the full cell would add a second, model-dependent periodic contribution instead of replacing only
    # the isolated model region's internal MM term.
    ase_atoms = Atoms(numbers=ml_numbers + [1] * n_link, pbc=False, calculator=calc)
    ase_atoms.info["charge"] = int(charge)
    ase_atoms.info["spin"] = int(spin)

    # --- E_MM^model: the ML atoms only, NoCutoff, with the SAME Amber parameters (parmed slice) ---
    mparm = parmed.load_file(prmtop_path)
    model_struct = mparm[real_ml_idx]                      # matching bonded/nonbonded params for the ML atoms
    model_sys = model_struct.createSystem(nonbondedMethod=mm_app_nocutoff(), constraints=None, rigidWater=False)
    # This literal implementation exists as a numerical oracle. Reference avoids the CPU platform's
    # single-precision force storage and makes symbolic-vs-literal comparisons meaningful.
    _model_plat = mm.Platform.getPlatformByName("Reference")
    model_ctx = mm.Context(model_sys, mm.VerletIntegrator(1.0 * unit.femtoseconds), _model_plat)

    idx = np.asarray(real_ml_idx, dtype=int)
    particle_labels = {
        i: f"{by_index[i].residue.name}{by_index[i].residue.id}/{by_index[i].name}"
        for i in real_ml_idx
    }
    E_SCALE = 1.0 / (ase.units.kJ / ase.units.mol)
    F_SCALE = 10.0 / (ase.units.kJ / ase.units.mol)
    positions = np.empty((n_ml + n_link, 3), dtype=float)
    evaluation = 0

    def compute(state):
        nonlocal evaluation
        evaluation += 1
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        if not np.all(np.isfinite(pos)):
            bad = np.argwhere(~np.isfinite(pos))[:8].tolist()
            raise FloatingPointError(
                f"ONIOM evaluation {evaluation}: input positions contain NaN/Inf at "
                f"[particle,xyz] {bad}"
            )
        positions[:n_ml] = pos[idx]
        if n_link:
            r_ml = pos[link_ml_i]
            vec = pos[link_mm_i] - r_ml
            R = np.linalg.norm(vec, axis=1)
            if np.any(R < 1e-6):
                k = int(np.argmin(R))
                raise ValueError(f"Degenerate ML/MM boundary bond ML={link_ml_i[k]}--MM={link_mm_i[k]}: "
                                 f"{R[k]:.3e} A")
            np.multiply(vec, link_g[:, None], out=positions[n_ml:])
            positions[n_ml:] += r_ml
        ase_atoms.set_positions(positions)
        # E_ML^model (eV -> kJ/mol) on ML + link-H
        e_ml = float(ase_atoms.get_potential_energy(apply_constraint=False)) * E_SCALE
        _require_finite_component("E_ML energy", e_ml, evaluation)
        f_ml = np.asarray(ase_atoms.get_forces(apply_constraint=False), dtype=float) * F_SCALE  # kJ/mol/nm
        if f_ml.shape != (n_ml + n_link, 3):
            raise ValueError(
                f"ONIOM evaluation {evaluation}: E_ML force shape {f_ml.shape}, expected "
                f"{(n_ml + n_link, 3)}"
            )
        _require_finite_component("E_ML forces", f_ml, evaluation)
        # E_MM^model (already kJ/mol, kJ/mol/nm) on the ML atoms only
        model_ctx.setPositions(pos[idx] * NM_PER_ANG)
        mst = model_ctx.getState(getEnergy=True, getForces=True)
        e_mm = mst.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
        _require_finite_component("E_MM_model energy", e_mm, evaluation)
        f_mm = np.asarray(mst.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))
        if f_mm.shape != (n_ml, 3):
            raise ValueError(
                f"ONIOM evaluation {evaluation}: E_MM_model force shape {f_mm.shape}, expected {(n_ml, 3)}"
            )
        _require_finite_component("E_MM_model forces", f_mm, evaluation)
        energy = e_ml - e_mm
        forces = np.zeros((pos.shape[0], 3), dtype=float)
        forces[idx] = f_ml[:n_ml]                           # ML real atoms: F_ML - F_MM(model)
        forces[idx] -= f_mm
        for k in range(n_link):                           # link-H force (ML only) via the scaled Jacobian
            f_h = f_ml[n_ml + k]
            forces[link_ml_i[k]] += (1.0 - link_g[k]) * f_h
            forces[link_mm_i[k]] += link_g[k] * f_h
        if diagnostics is not None:
            diagnostics.clear()
            diagnostics.update(
                evaluation=evaluation,
                e_ml_kjmol=float(e_ml),
                e_mm_model_kjmol=float(e_mm),
                model_positions_ang=positions.copy(),
                f_ml_kjmol_nm=f_ml.copy(),
                f_mm_model_kjmol_nm=f_mm.copy(),
                correction_forces_kjmol_nm=forces.copy(),
                real_ml_indices=idx.copy(),
                link_ml_indices=link_ml_i.copy(),
                link_mm_indices=link_mm_i.copy(),
                link_g=link_g.copy(),
            )
        _require_finite_component("ONIOM correction energy", energy, evaluation)
        _require_finite_component("ONIOM correction forces", forces, evaluation)
        _require_openmm_force_range(
            "E_MM_model forces", f_mm, evaluation, particle_indices=idx,
            particle_labels=particle_labels)
        _require_openmm_force_range(
            "ONIOM correction forces", forces, evaluation,
            particle_labels=particle_labels)
        # Return the native float64 work array.  PythonForce converts it to the Context precision itself;
        # pre-casting here only discards cancellation precision on a double-precision ML/MM Context.
        return energy, forces

    force = mm.PythonForce(compute)
    force.setName("FEScout ONIOM correction")
    force.setForceGroup(31)
    force.setUsesPeriodicBoundaryConditions(False)
    return force


def _require_finite_component(name, value, evaluation: int) -> None:
    """Fail at the first non-finite ONIOM component, before it becomes an opaque coordinate NaN."""
    import numpy as np

    arr = np.asarray(value)
    if np.all(np.isfinite(arr)):
        return
    bad = np.argwhere(~np.isfinite(arr))[:8].tolist()
    finite = np.abs(arr[np.isfinite(arr)])
    max_finite = float(finite.max()) if finite.size else None
    raise FloatingPointError(
        f"ONIOM evaluation {evaluation}: {name} contains NaN/Inf at indices {bad}; "
        f"max_abs_finite={max_finite}"
    )


def _require_openmm_force_range(
        name, value, evaluation: int, particle_indices=None, particle_labels=None) -> None:
    """Fail before OpenMM's common-platform fixed-point force buffer overflows.

    CUDA/OpenCL/HIP add every force to a signed 64-bit buffer after multiplying it by 2**32, so one
    Cartesian component must satisfy ``abs(F) < 2**31`` in kJ/mol/nm.  Subtractive ONIOM can encounter
    much larger *intermediate* MM-model forces even when the intended high-minus-low result is moderate.
    Once converted, those terms cannot be cancelled reliably; report the physical collapse instead of
    allowing an opaque coordinate NaN several steps later.
    """
    import numpy as np

    arr = np.asarray(value)
    if arr.size == 0:
        return
    flat = int(np.argmax(np.abs(arr)))
    row, axis = np.unravel_index(flat, arr.shape)
    component = float(arr[row, axis])
    limit = float(2**31)
    if abs(component) < limit:
        return
    particle = int(particle_indices[row]) if particle_indices is not None else int(row)
    atom = ""
    if particle_labels is not None and particle in particle_labels:
        atom = f", atom={particle_labels[particle]}"
    raise FloatingPointError(
        f"ONIOM evaluation {evaluation}: {name} exceeds the OpenMM common-platform force range "
        f"abs(F)<2**31 kJ/mol/nm at particle={particle}, axis={'xyz'[axis]}, "
        f"component={component:.9g}{atom}; the model geometry has entered a singular/overlap regime"
    )


def mm_app_nocutoff():
    import openmm.app as app
    return app.NoCutoff
