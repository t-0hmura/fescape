"""OpenMM-ML system construction with explicit molecular/PBC conventions.

The native mechanical embedding is used when its API and the requested system
are supported.  A locally scoped, pinned upstream backport supplies the same
link-atom Hamiltonian on OpenMM-ML 1.7 and handles two known upstream edge cases.
No installed package or global potential registry is modified.

The ASE bridge follows OpenMM-ML's ASEPotentialImpl.  Its source attribution and
the deliberately limited backport changes are in _vendor/openmmml/PROVENANCE.md.
"""
from __future__ import annotations

import inspect
from importlib import metadata
from typing import Callable, Iterable

import numpy as np

from ._vendor.openmmml import UPSTREAM_SHA


def _version(distribution: str) -> str:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return "unknown"


def _source_hashes(native: bool) -> dict:
    """Identify installed development sources whose version can still be 1.7."""
    import hashlib
    from pathlib import Path
    from openmmml import mlpotential

    if native:
        from openmmml.embeddings import mechanicalembedding, utilities
    else:
        from ._vendor.openmmml import mechanicalembedding, utilities
    return {module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
            for module in (mlpotential, mechanicalembedding, utilities)}


def _native_reasons(topology, mm_system, link_bonds, ml_long_range) -> list[str]:
    """Conservatively route unsupported APIs and known upstream defects."""
    import openmm
    from openmmml import MLPotential

    reasons = []
    parameters = inspect.signature(MLPotential.createMixedSystem).parameters
    if not {"embedding", "returnInfo"} <= parameters.keys():
        reasons.append("installed OpenMM-ML lacks embedding/returnInfo API")
    if not hasattr(openmm.PythonForce, "setParticles"):
        reasons.append("installed OpenMM lacks PythonForce.setParticles")
    # 8.6.1 is the minimum supported by the pinned native upstream, even where
    # an earlier build happens to expose the same Python signatures.
    import re
    version = tuple(int(v) for v in re.findall(r"\d+", openmm.version.version)[:3])
    if version < (8, 6, 1):
        reasons.append("native upstream requires OpenMM >=8.6.1")
    if any(atom.element is None for atom in topology.atoms()):
        reasons.append("upstream link utility reads elements of MM virtual sites")
    if link_bonds and ml_long_range and mm_system.usesPeriodicBoundaryConditions():
        reasons.append("upstream PME subtraction lacks link-site particles")
    return reasons


class _ASECallback:
    """Evaluate selected particles; OpenMM distributes virtual-site forces."""

    def __init__(self, atoms, selected, num_particles, subset_state, periodic,
                 coordinate_transform):
        self.atoms = atoms
        self.selected = np.asarray(selected, dtype=int)
        self.num_particles = num_particles
        self.subset_state = subset_state
        self.periodic = periodic
        self.coordinate_transform = coordinate_transform
        self.evaluation = 0

    def __call__(self, state):
        import ase.units
        from openmm import unit
        from .mlmm import _require_finite_component, _require_openmm_force_range

        self.evaluation += 1
        positions = state.getPositions(asNumpy=True).value_in_unit(unit.angstrom)
        if not self.subset_state:
            positions = positions[self.selected]
        box = None
        if self.periodic:
            box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.angstrom)
            # Carry the actual current box even for an isolated capped model;
            # pbc=False determines the ASE Hamiltonian, independently of cell.
            self.atoms.set_cell(box)
        if self.coordinate_transform is not None:
            positions = np.asarray(self.coordinate_transform(positions, box), dtype=float)
        if positions.shape != (len(self.selected), 3):
            raise ValueError("ML coordinate transform changed the selected atom shape")
        _require_finite_component("E_ML positions", positions, self.evaluation)
        self.atoms.set_positions(positions)
        energy = self.atoms.get_potential_energy(apply_constraint=False)/(ase.units.kJ/ase.units.mol)
        forces = np.asarray(self.atoms.get_forces(apply_constraint=False), dtype=float)*10/(ase.units.kJ/ase.units.mol)
        if forces.shape != (len(self.selected), 3):
            raise ValueError("ASE calculator returned forces with an incorrect atom shape")
        _require_finite_component("E_ML energy", energy, self.evaluation)
        _require_finite_component("E_ML forces", forces, self.evaluation)
        _require_openmm_force_range("E_ML forces", forces, self.evaluation,
                                   particle_indices=self.selected)
        if self.subset_state:
            return energy, forces
        result = np.zeros((self.num_particles, 3))
        result[self.selected] = forces
        return energy, result


class _ASEPotential:
    """Per-instance MLPotentialImpl protocol; no factory registration needed."""

    def __init__(self, calculator, charge, spin, periodic, ml_pbc,
                 coordinate_transform=None):
        self.calculator = calculator
        self.charge = charge
        self.spin = spin
        self.periodic = periodic
        self.ml_pbc = ml_pbc
        self.coordinate_transform = coordinate_transform

    def getSupportedEmbeddings(self):
        return []

    def getMLLongRange(self):
        return None  # MechanicalEmbedding consumes the explicit mlLongRange.

    def addForces(self, topology, system, atoms, forceGroup, **args):
        import ase
        import openmm
        from .mlmm import _validate_charge_spin

        topology_atoms = list(topology.atoms())
        selected = list(range(len(topology_atoms))) if atoms is None else list(atoms)
        included = [topology_atoms[i] for i in selected]
        if any(atom.element is None for atom in included):
            raise ValueError("All selected ML atoms must have elements defined; MM virtual sites cannot be ML atoms")
        numbers = [atom.element.atomic_number for atom in included]
        _validate_charge_spin(numbers, self.charge, self.spin)
        ase_atoms = ase.Atoms(numbers=numbers, pbc=self.ml_pbc, calculator=self.calculator)
        ase_atoms.info.update(charge=self.charge, spin=self.spin)
        subset_state = atoms is not None and hasattr(openmm.PythonForce, "setParticles")
        callback = _ASECallback(ase_atoms, selected, system.getNumParticles(), subset_state,
                                self.periodic, self.coordinate_transform)
        force = openmm.PythonForce(callback)
        force.setForceGroup(forceGroup)
        force.setUsesPeriodicBoundaryConditions(self.periodic)
        if subset_state:
            force.setParticles(selected)
        system.addForce(force)


class _CoimageSelected:
    """Cache real-ML/cap connectivity for the isolated model's image rule."""

    def __init__(self, topology, selected, links):
        from .geometry import MoleculeGraph

        local = {global_index: index for index, global_index in enumerate(selected)}
        self.bonds = [(local[a.index], local[b.index]) for a, b in topology.bonds()
                      if a.index in local and b.index in local]
        self.bonds.extend((local[ml], len(selected)+cap) for cap, (ml, _) in enumerate(links))
        self.selected = tuple(range(len(selected)+len(links)))
        self.graph = MoleculeGraph(len(self.selected), self.bonds)

    def __call__(self, positions, box):
        from .geometry import coimage_selection

        return coimage_selection(positions, self.selected, self.bonds, box, graph=self.graph)


def _potential(impl):
    from openmmml import MLPotential

    # OpenMM-ML 1.7 lacks the generic ASE factory, while createSystem() and the
    # per-instance MLPotentialImpl protocol are common to both supported APIs.
    potential = MLPotential.__new__(MLPotential)
    potential._impl = impl
    return potential


def _configure_link_mode(result, topology, links, link_mode):
    """Keep upstream mechanics; optionally replace only its appended cap sites."""
    import openmm
    from ._vendor.openmmml.utilities import COVALENT_RADII

    system = result["system"]
    mapping = result["oldToNew"]
    caps = sorted(set(range(system.getNumParticles()))-set(mapping))
    if len(caps) != len(links):
        raise ValueError("Upstream cap count does not match the ML/MM boundary bonds")
    atoms = list(topology.atoms())
    metadata = []
    for cap, (ml, mm) in zip(caps, links):
        site = system.getVirtualSite(cap)
        mapped_ml, mapped_mm = mapping[ml], mapping[mm]
        if (not isinstance(site, openmm.LocalCoordinatesSite)
                or site.getNumParticles() != 2
                or site.getParticle(0) != mapped_ml or site.getParticle(1) != mapped_mm):
            raise ValueError("Upstream cap layout no longer matches the pinned two-parent link model")
        record = dict(cap=cap, ml=ml, mm=mm, system_ml=mapped_ml, system_mm=mapped_mm)
        if link_mode == "scaled":
            ml_element, mm_element = atoms[ml].element, atoms[mm].element
            if ml_element is None or mm_element is None:
                raise ValueError("Scaled link atoms require elements on both boundary parents")
            r_ml = COVALENT_RADII[ml_element.atomic_number]
            r_mm = COVALENT_RADII[mm_element.atomic_number]
            scale = float((r_ml+COVALENT_RADII[1])/(r_ml+r_mm))
            system.setVirtualSite(cap, openmm.TwoParticleAverageSite(
                mapped_ml, mapped_mm, 1-scale, scale))
            record["scale"] = scale
        metadata.append(record)
    return metadata


def create_mixed_system(topology, mm_system, ml_atoms: Iterable[int], calculator,
                        charge=0, spin=1, *, ml_long_range=False, force_group=0,
                        implementation="auto", coordinate_transform: Callable | None = None,
                        link_atom_distances=None, link_mode="fixed") -> dict:
    """Construct upstream mechanical ML/MM with fixed or scaled link-H sites.

    ``spin`` is the spin multiplicity.  ``ml_long_range=False`` evaluates an
    isolated ASE model and retains MM electrostatics between ML periodic images.
    True requires a genuinely periodic, electrostatically long-range calculator;
    it evaluates ASE with PBC and subtracts ML--ML PME from the MM model.

    ``coordinate_transform(positions_A, box_A)`` receives selected real ML atoms
    followed by caps, and must only translate atoms by locally constant lattice
    vectors: returned forces are unchanged by such a transformation.  Molecular
    boundary parents must already be in one continuous image before OpenMM
    computes its LocalCoordinatesSite positions.  Input objects are not mutated.
    Periodic isolated ML models use FEScout's selected-component coimaging rule
    by default, with each cap attached to its ML parent in the imaging graph.

    ``link_mode='fixed'`` retains upstream's fixed-distance LocalCoordinatesSite.
    ``'scaled'`` replaces just those sites with TwoParticleAverageSite and
    ``r_H = (1-g)*r_ML + g*r_MM``, using constant
    ``g = (covalent_radius_ML + covalent_radius_H)/(covalent_radius_ML + covalent_radius_MM)``
    from the pinned upstream radius table. Fixed ``link_atom_distances`` overrides
    are accepted only with ``link_mode='fixed'``. OpenMM propagates cap forces to
    both real parents for either virtual-site definition.
    """
    import openmm
    from ._vendor.openmmml.mechanicalembedding import MechanicalEmbedding
    from ._vendor.openmmml.utilities import findLinkBonds

    if implementation not in ("auto", "native", "backport"):
        raise ValueError("implementation must be auto, native, or backport")
    if link_mode not in ("fixed", "scaled"):
        raise ValueError("link_mode must be fixed or scaled")
    if link_mode == "scaled" and link_atom_distances is not None:
        raise ValueError("link_atom_distances is a fixed-distance override and requires link_mode='fixed'")
    if not isinstance(ml_long_range, bool):
        raise ValueError("ml_long_range must be a boolean")
    if not 0 <= force_group <= 31:
        raise ValueError("force_group must lie between 0 and 31")
    if topology.getNumAtoms() != mm_system.getNumParticles():
        raise ValueError("MM topology and System particle counts do not agree")
    selected = list(ml_atoms)  # Materialize once, including for constraint removal.
    if (not selected or any(not isinstance(i, (int, np.integer)) for i in selected)
            or len(set(selected)) != len(selected)
            or min(selected) < 0 or max(selected) >= topology.getNumAtoms()):
        raise ValueError("ml_atoms must contain unique, valid atom indices")
    selected = [int(i) for i in selected]
    topology_atoms = list(topology.atoms())
    if any(topology_atoms[i].element is None or mm_system.isVirtualSite(i) for i in selected):
        raise ValueError("Selected ML atoms must be physical atoms with elements defined")
    links = findLinkBonds(topology, selected)
    reasons = _native_reasons(topology, mm_system, links, ml_long_range)
    if implementation == "native" and reasons:
        raise ValueError("Native OpenMM-ML cannot handle this system: " + "; ".join(reasons))
    use_native = implementation != "backport" and not reasons
    periodic = bool(mm_system.usesPeriodicBoundaryConditions())
    ml_pbc = periodic and ml_long_range
    if coordinate_transform is None and periodic and not ml_long_range:
        coordinate_transform = _CoimageSelected(topology, selected, links)
    impl = _ASEPotential(calculator, charge, spin, periodic, ml_pbc, coordinate_transform)
    args = dict(mlLongRange=ml_long_range)
    if link_atom_distances is not None:
        args["linkAtomDistances"] = list(link_atom_distances)
    if use_native:
        result = _potential(impl).createMixedSystem(
            topology, mm_system, selected, removeConstraints=True, forceGroup=force_group,
            embedding="mechanical", returnInfo=True, **args)
    else:
        result = MechanicalEmbedding().createMixedSystem(
            impl, topology, mm_system, selected, force_group, False, returnInfo=True, **args)
        mapped_ml = {result["oldToNew"][i] for i in selected}
        system = result["system"]
        for index in reversed(range(system.getNumConstraints())):
            a, b, _ = system.getConstraintParameters(index)
            if a in mapped_ml and b in mapped_ml:
                system.removeConstraint(index)
    link_metadata = _configure_link_mode(result, topology, links, link_mode)
    result["implementation"] = "openmmml-native" if use_native else "openmmml-backport"
    result["provenance"] = dict(
        upstream_reference_sha=UPSTREAM_SHA,
        source_sha256=_source_hashes(use_native),
        openmm_version=openmm.version.version,
        openmmml_version=_version("openmmml"),
        embedding="mechanical", link_mode=link_mode,
        cap_model=("fixed-distance LocalCoordinatesSite" if link_mode == "fixed"
                   else "scaled TwoParticleAverageSite"),
        link_atoms=link_metadata, link_radius_reference_sha=UPSTREAM_SHA,
        ml_long_range=ml_long_range, ml_pbc=ml_pbc,
        mm_ml_image_electrostatics="subtracted" if ml_pbc else "retained",
        coordinate_transform=coordinate_transform is not None,
        image_convention=("selected-component coimage with cap-parent bonds"
                          if isinstance(coordinate_transform, _CoimageSelected) else
                          "caller-supplied lattice translations" if coordinate_transform is not None else
                          "periodic ASE" if ml_pbc else "input molecular image"),
        fallback_reasons=reasons if not use_native else [],
        forced_backport=implementation == "backport",
        ase_bridge="fescout per-instance ASE adapter",
    )
    return result


def create_ml_system(topology, calculator, charge=0, spin=1, *,
                     coordinate_transform: Callable | None = None,
                     remove_cm_motion=True, force_group=0) -> dict:
    """Build a pure ML System directly through OpenMM-ML, without an MM model.

    Topology box vectors select a periodic ASE model.  Elementless MM virtual
    sites are rejected; atom identities/counts are never silently changed.
    """
    import openmm

    if not 0 <= force_group <= 31:
        raise ValueError("force_group must lie between 0 and 31")
    periodic = topology.getPeriodicBoxVectors() is not None
    impl = _ASEPotential(calculator, charge, spin, periodic, periodic, coordinate_transform)
    system = _potential(impl).createSystem(topology, removeCMMotion=remove_cm_motion)
    for force in system.getForces():
        if isinstance(force, openmm.PythonForce):
            force.setForceGroup(force_group)
    return dict(
        system=system, topology=topology, oldToNew=list(range(topology.getNumAtoms())),
        implementation="openmmml-createSystem",
        provenance=dict(openmm_version=openmm.version.version,
                        openmmml_version=_version("openmmml"), ml_pbc=periodic,
                        ase_bridge="fescout per-instance ASE adapter"),
    )
