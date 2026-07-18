"""fescout's own additive-mechanical-embedding ML/MM system builder (no openmm-ml dependency).

E_total = E_ML(ML region [+ link-H])  +  E_MM  +  E_ML-MM

- ``carve_mm_system`` returns E_MM + E_ML-MM: it removes the bonded terms INTERNAL to the ML set (keeping the
  boundary-crossing bond/angle/torsion terms — those are the bonded part of the ML-MM coupling) and excludes
  every ML-ML nonbonded pair (its LJ + Coulomb is supplied by the ML potential instead). This is a from-scratch
  reimplementation of the MM half of openmm-ml's ``MLPotential.createMixedSystem`` (which fescout dropped).
- ``build_ml_force`` returns an ``openmm.PythonForce`` that evaluates E_ML on the ML region with the backend
  ASE calculator (mechanical embedding: the ML calc sees no external MM charges). It gets the FULL-system
  positions each step (an openmm.PythonForce callback receives every atom), so a later phase can place a
  link-H per ML-MM boundary bond and redistribute its force to the two real atoms; this Phase-1 version
  assumes the ML region is a whole molecule (no boundary bonds) and is a drop-in match for the openmm-ml
  'ase' path it replaces.

Heavy imports (openmm, ase) are LOCAL so importing this module stays thin.
"""
from __future__ import annotations


def carve_mm_system(system, ml_atoms, remove_constraints: bool = True):
    """Return a NEW System equal to E_MM + E_ML-MM (the input System is untouched).

    Must run on the pure-MM System BEFORE the ML ``PythonForce`` is added — XmlSerializer cannot serialize a
    PythonForce, and this uses an XML round-trip to genuinely delete the internal bonded terms (OpenMM's
    HarmonicBond/Angle/PeriodicTorsion forces expose no removeBond/Angle/Torsion)."""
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

    # (b) exclude every ML-ML nonbonded pair so its LJ+Coulomb is not double-counted with E_ML. (OpenMM keeps
    # the PME reciprocal-space correction for excluded pairs, subtracting the erf term at the particle charges.)
    ml_list = list(int(a) for a in ml_atoms)
    for force in new_system.getForces():
        if isinstance(force, mm.NonbondedForce):
            for i in range(len(ml_list)):
                for j in range(i):
                    force.addException(ml_list[i], ml_list[j], 0.0, 1.0, 0.0, True)  # replace an existing exc
        elif isinstance(force, mm.CustomNonbondedForce):
            existing = set(tuple(force.getExclusionParticles(k)) for k in range(force.getNumExclusions()))
            for i in range(len(ml_list)):
                a1 = ml_list[i]
                for j in range(i):
                    a2 = ml_list[j]
                    if (a1, a2) not in existing and (a2, a1) not in existing:
                        force.addExclusion(a1, a2)
    return new_system


def build_ml_force(topology, ml_atoms, calc, charge: int = 0, spin: int = 1):
    """An ``openmm.PythonForce`` that computes E_ML on the ML region with the backend ASE ``calc``.

    Mechanical embedding: the ML calc sees only the ML atoms (no external MM point charges). Units mirror
    openmm-ml's ASE path exactly (eV -> kJ/mol, eV/A -> kJ/mol/nm). Phase-1: no link-H (the ML region is
    assumed whole); the callback still returns forces for ALL particles so link-H redistribution can slot in
    later."""
    import ase.units
    import numpy as np
    import openmm as mm
    from ase import Atoms
    from openmm import unit

    ml_idx = [int(a) for a in ml_atoms]
    by_index = {a.index: a for a in topology.atoms()}
    numbers = [by_index[i].element.atomic_number for i in ml_idx]     # ML atoms carry real elements
    pbc = topology.getPeriodicBoxVectors() is not None

    ase_atoms = Atoms(numbers=numbers, pbc=pbc, calculator=calc)
    ase_atoms.info["charge"] = int(charge)
    ase_atoms.info["spin"] = int(spin)                                # multiplicity 2S+1 (singlet = 1)
    idx = np.asarray(ml_idx, dtype=int)
    E_SCALE = 1.0 / (ase.units.kJ / ase.units.mol)                    # eV     -> kJ/mol
    F_SCALE = 10.0 / (ase.units.kJ / ase.units.mol)                   # eV/Ang -> kJ/mol/nm

    def compute(state):
        pos = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        ase_atoms.set_positions(pos[idx])
        if pbc:
            ase_atoms.set_cell(state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom))
        energy = float(ase_atoms.get_potential_energy(apply_constraint=False)) * E_SCALE
        f = np.asarray(ase_atoms.get_forces(apply_constraint=False), dtype=float)
        forces = np.zeros((pos.shape[0], 3), dtype=np.float32)
        forces[idx] = f * F_SCALE
        return energy, forces

    force = mm.PythonForce(compute)
    force.setUsesPeriodicBoundaryConditions(pbc)
    return force
