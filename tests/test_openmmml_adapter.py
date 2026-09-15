"""Analytic Reference tests: upstream mechanical embedding without ML weights."""
import copy

import numpy as np
import pytest

mm = pytest.importorskip("openmm")
pytest.importorskip("openmmml")
pytest.importorskip("ase")
from openmm import app, unit
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase import units as ase_units

from fescout.openmmml_adapter import (
    _ASECallback, _native_reasons, create_mixed_system, create_ml_system,
)


class QuadraticCalculator(Calculator):
    """E=17/2 sum((x^2+2y^2+3z^2)), in nm and kJ/mol."""
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        xyz = self.atoms.positions/10
        weights = np.array([1, 2, 3])
        kj_per_mol_in_ev = ase_units.kJ/ase_units.mol
        self.results = {
            "energy": 0.5*17*np.sum(weights*xyz**2)*kj_per_mol_in_ev,
            "forces": -17*weights*xyz/10*kj_per_mol_in_ev,
        }


class PairCalculator(Calculator):
    """Translation-invariant analytic model, including all ML/cap pairs."""
    implemented_properties = ["energy", "forces"]

    def calculate(self, atoms=None, properties=("energy", "forces"), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        positions = self.atoms.positions
        delta = positions[:, None, :]-positions[None, :, :]
        self.results = {"energy": 0.25*np.sum(delta**2),
                        "forces": -np.sum(delta, axis=1)}


def electrostatics(charges, periodic):
    system = mm.System()
    force = mm.NonbondedForce()
    for charge in charges:
        system.addParticle(12)
        force.addParticle(charge, 1, 0)
    if periodic:
        system.setDefaultPeriodicBoxVectors(mm.Vec3(2.5, 0, 0), mm.Vec3(0, 2.5, 0), mm.Vec3(0, 0, 2.5))
        force.setNonbondedMethod(mm.NonbondedForce.PME)
        force.setCutoffDistance(0.9)
        force.setPMEParameters(3, 32, 32, 32)
    system.addForce(force)
    return system


def fixture_system(num_links=2, periodic=True):
    topology = app.Topology()
    residue = topology.addResidue("TEST", topology.addChain())
    atoms = [topology.addAtom("C", app.element.carbon, residue) for _ in range(4)]
    links = [(0, 2), (1, 3)][:num_links]
    for a, b in links:
        topology.addBond(atoms[a], atoms[b])
    positions = np.array([[0.3, 0.2, 0.1], [0.55, 0.3, 0.2],
                          [0.42, 0.45, 0.15], [0.7, 0.55, 0.3]])
    charges = [0.3, -0.3, 0.2, -0.2]
    system = electrostatics(charges, periodic)
    if periodic:
        topology.setPeriodicBoxVectors(system.getDefaultPeriodicBoxVectors())
    return topology, system, positions, links, charges


def evaluate(system, positions):
    integrator = mm.VerletIntegrator(0.001)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    context.computeVirtualSites()
    state = context.getState(energy=True, forces=True, positions=True)
    result = (state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
              state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole/unit.nanometer),
              state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    del context, integrator
    return result


def cap_oracle(positions, links, distance, link_mode="fixed", scale=107/150):
    model_positions = list(positions[:2])
    projections = []
    for a, b in links:
        delta = positions[b]-positions[a]
        length = np.linalg.norm(delta)
        direction = delta/length
        if link_mode == "scaled":
            # Independent transcription of upstream's C=75 pm, H=32 pm table.
            model_positions.append(positions[a]+scale*delta)
            projections.append(scale*np.eye(3))
        else:
            model_positions.append(positions[a]+distance*direction)
            projections.append(distance/length*(np.eye(3)-np.outer(direction, direction)))
    model_positions = np.array(model_positions)
    weights = np.array([1, 2, 3])
    energy = 0.5*17*np.sum(weights*model_positions**2)
    raw_forces = -17*weights*model_positions
    forces = np.zeros((4, 3))
    forces[:2] = raw_forces[:2]
    for i, (a, b) in enumerate(links):
        projected = projections[i]@raw_forces[2+i]
        forces[a] += raw_forces[2+i]-projected
        forces[b] += projected
    return energy, forces, model_positions


@pytest.mark.parametrize("num_links", [0, 1, 2])
@pytest.mark.parametrize("ml_long_range", [False, True])
@pytest.mark.parametrize("link_mode", ["fixed", "scaled"])
def test_backport_matches_independent_pme_and_cap_oracle(num_links, ml_long_range, link_mode):
    topology, system, positions, links, charges = fixture_system(num_links)
    full_energy, full_forces, _ = evaluate(system, positions)
    # Short-range ML replaces direct-space pair electrostatics; long-range ML
    # replaces the complete periodic ML subset. The calculator is analytic, so
    # this verifies assembly rather than claiming physical long-range accuracy.
    subset = electrostatics(charges[:2], ml_long_range)
    subset_energy, subset_forces, _ = evaluate(subset, positions[:2])
    distance = 0.11
    model_energy, model_forces, model_positions = cap_oracle(positions, links, distance, link_mode)
    original = mm.XmlSerializer.serialize(system)
    result = create_mixed_system(
        topology, system, iter([0, 1]), QuadraticCalculator(), spin=1+num_links % 2,
        ml_long_range=ml_long_range, force_group=3, implementation="backport", link_mode=link_mode,
        link_atom_distances=[(a, b, distance) for a, b in links] if link_mode == "fixed" else None)
    assert mm.XmlSerializer.serialize(system) == original
    assert topology.getNumAtoms() == 4
    assert result["oldToNew"] == [0, 1, 2, 3]
    mixed = result["system"]
    assert mixed.getNumParticles() == result["topology"].getNumAtoms() == 4+num_links
    energy, forces, final = evaluate(mixed, np.vstack([positions, np.zeros((num_links, 3))]))
    expected_forces = full_forces+model_forces
    expected_forces[:2] -= subset_forces
    assert energy == pytest.approx(full_energy+model_energy-subset_energy, abs=2e-5)
    np.testing.assert_allclose(forces[:4], expected_forces, rtol=2e-6, atol=2e-4)
    np.testing.assert_allclose(final[4:], model_positions[2:], atol=1e-12)
    assert result["provenance"]["ml_pbc"] is ml_long_range
    assert result["provenance"]["mm_ml_image_electrostatics"] == (
        "subtracted" if ml_long_range else "retained")
    assert result["provenance"]["link_mode"] == link_mode
    for index in range(4, 4+num_links):
        site_class = mm.LocalCoordinatesSite if link_mode == "fixed" else mm.TwoParticleAverageSite
        assert isinstance(mixed.getVirtualSite(index), site_class)
    if link_mode == "scaled":
        for record in result["provenance"]["link_atoms"]:
            assert record["scale"] == pytest.approx(107/150)
    if ml_long_range:
        subtract = next(f for f in mixed.getForces() if isinstance(f, mm.CustomCVForce))
        assert subtract.getCollectiveVariable(0).getNumParticles() == 4+num_links


@pytest.mark.parametrize("link_mode", ["fixed", "scaled"])
@pytest.mark.parametrize("method", ["oniom", "qmmm"])
def test_cap_force_matches_finite_difference(link_mode, method):
    topology, system, positions, links, _ = fixture_system(1, periodic=False)
    result = create_mixed_system(topology, system, [0, 1], QuadraticCalculator(),
                                 spin=2, implementation="backport", force_group=3, link_mode=link_mode,
                                 method=method)
    mixed = result["system"]
    padded = np.vstack([positions, np.zeros((1, 3))])
    _, forces, final = evaluate(mixed, padded)
    # Upstream covalent radii give C=75 pm, H=32 pm.
    scale = 1.07/1.52 if method == "oniom" else 107/150
    expected = 0.107 if link_mode == "fixed" else scale*np.linalg.norm(final[2]-final[0])
    assert np.linalg.norm(final[4]-final[0]) == pytest.approx(expected, abs=1e-12)
    step = 1e-5
    for particle, axis in ((0, 0), (0, 1), (2, 1), (2, 2)):
        plus, minus = padded.copy(), padded.copy()
        plus[particle, axis] += step
        minus[particle, axis] -= step
        ep = evaluate(mixed, plus)[0]
        em = evaluate(mixed, minus)[0]
        assert forces[particle, axis] == pytest.approx(-(ep-em)/(2*step), rel=2e-6, abs=2e-4)


@pytest.mark.parametrize("skew", [False, True])
@pytest.mark.parametrize("link_mode", ["fixed", "scaled"])
def test_default_isolated_coimage_is_invariant_to_component_lattice_translations(skew, link_mode):
    topology, system, positions, _, _ = fixture_system(2, True)
    box = np.array([[2.5, 0, 0], [0.3 if skew else 0, 2.4, 0],
                    [0.1 if skew else 0, 0.2 if skew else 0, 2.3]])
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in box))
    topology.setPeriodicBoxVectors(system.getDefaultPeriodicBoxVectors())
    result = create_mixed_system(topology, system, [0, 1], PairCalculator(),
                                 implementation="backport", link_mode=link_mode)
    assert result["provenance"]["ml_pbc"] is False
    assert result["provenance"]["image_convention"].startswith("selected-component")
    original_positions = positions.copy()
    original = evaluate(result["system"], np.vstack([positions, np.zeros((2, 3))]))
    moved = positions.copy()
    # Translate both the ML and MM parent so native LocalCoordinatesSite still
    # sees a continuous boundary bond. The attached cap must be coimaged too.
    moved[[1, 3]] += box[1]-box[2]
    translated = evaluate(result["system"], np.vstack([moved, np.zeros((2, 3))]))
    assert translated[0] == pytest.approx(original[0], abs=1e-6)
    np.testing.assert_allclose(translated[1][:4], original[1][:4], atol=1e-5)
    np.testing.assert_array_equal(positions, original_positions)


def test_fixed_and_scaled_caps_respond_differently_to_boundary_stretch():
    topology, system, positions, _, _ = fixture_system(1, False)
    # Set the C--C parent length to the covalent-radius sum: both modes coincide
    # here. Stretching the same physical boundary separates their definitions.
    positions[2] = positions[0]+np.array([0.15, 0, 0])
    stretched = positions.copy()
    stretched[2] = positions[0]+np.array([0.24, 0, 0])
    systems = {mode: create_mixed_system(topology, system, [0, 1], PairCalculator(), spin=2,
                                        implementation="backport", link_mode=mode)["system"]
               for mode in ("fixed", "scaled")}
    for mode, mixed in systems.items():
        reference = evaluate(mixed, np.vstack([positions, np.zeros((1, 3))]))[2]
        changed = evaluate(mixed, np.vstack([stretched, np.zeros((1, 3))]))[2]
        assert np.linalg.norm(reference[4]-reference[0]) == pytest.approx(0.107)
        expected = 0.107 if mode == "fixed" else 0.24*107/150
        assert np.linalg.norm(changed[4]-changed[0]) == pytest.approx(expected)


def test_scaled_links_reject_fixed_distance_override_and_invalid_mode():
    topology, system, _, _, _ = fixture_system(1, False)
    with pytest.raises(ValueError, match="fixed-distance override"):
        create_mixed_system(topology, system, [0, 1], PairCalculator(), spin=2,
                            link_mode="scaled", link_atom_distances=[(0, 2, 0.11)])
    with pytest.raises(ValueError, match="link_mode must be"):
        create_mixed_system(topology, system, [0, 1], PairCalculator(), spin=2, link_mode="unknown")


def test_scaled_links_require_mm_parent_element():
    topology, system, _, _, _ = fixture_system(1, False)
    list(topology.atoms())[2].element = None
    with pytest.raises(ValueError, match="both boundary parents"):
        create_mixed_system(topology, system, [0, 1], PairCalculator(), spin=2,
                            link_mode="scaled", implementation="backport")


@pytest.mark.parametrize("method", ["oniom", "qmmm"])
def test_backport_keeps_boundary_bond_and_removes_upstream_capped_angles(method):
    topology = app.Topology()
    residue = topology.addResidue("CHAIN", topology.addChain())
    atoms = [topology.addAtom("C", app.element.carbon, residue) for _ in range(4)]
    system = electrostatics([0]*4, False)
    bonds = mm.HarmonicBondForce()
    for a, b in ((0, 1), (1, 2), (2, 3)):
        topology.addBond(atoms[a], atoms[b])
        bonds.addBond(a, b, 0.15, 100)
        system.addConstraint(a, b, 0.15)
    system.addForce(bonds)
    angles = mm.HarmonicAngleForce()
    angles.addAngle(0, 1, 2, 2, 100)
    angles.addAngle(1, 2, 3, 2, 100)
    system.addForce(angles)
    result = create_mixed_system(topology, system, iter([0, 1]), QuadraticCalculator(),
                                 spin=2, implementation="backport", method=method)
    mixed = result["system"]
    hb = next(f for f in mixed.getForces() if isinstance(f, mm.HarmonicBondForce))
    ha = next(f for f in mixed.getForces() if isinstance(f, mm.HarmonicAngleForce))
    assert [tuple(hb.getBondParameters(i)[:2]) for i in range(hb.getNumBonds())] == [(1, 2), (2, 3)]
    expected_angles = [(0, 1, 2), (1, 2, 3)] if method == "oniom" else [(1, 2, 3)]
    assert [tuple(ha.getAngleParameters(i)[:3]) for i in range(ha.getNumAngles())] == expected_angles
    assert [tuple(mixed.getConstraintParameters(i)[:2]) for i in range(mixed.getNumConstraints())] == [(1, 2), (2, 3)]
    assert system.getNumConstraints() == 3


def test_mm_virtual_site_is_retained_but_not_sent_to_ase():
    topology, system, positions, _, _ = fixture_system(0, False)
    residue = list(topology.residues())[0]
    topology.addAtom("EP", None, residue)
    system.addParticle(0)
    system.setVirtualSite(4, mm.TwoParticleAverageSite(2, 3, 0.5, 0.5))
    system.getForce(0).addParticle(0, 1, 0)
    result = create_mixed_system(topology, system, [0, 1], QuadraticCalculator())
    assert result["implementation"] == "openmmml-backport"
    assert any("MM virtual sites" in reason for reason in result["provenance"]["fallback_reasons"])
    assert result["system"].isVirtualSite(4)
    assert result["oldToNew"] == list(range(5))
    expected_full_e, expected_full_f, _ = evaluate(system, np.vstack([positions, np.zeros((1, 3))]))
    subset_e, subset_f, _ = evaluate(electrostatics([0.3, -0.3], False), positions[:2])
    model_e, model_f, _ = cap_oracle(positions, [], 0.109)
    energy, forces, _ = evaluate(result["system"], np.vstack([positions, np.zeros((1, 3))]))
    assert energy == pytest.approx(expected_full_e+model_e-subset_e, abs=1e-6)
    expected_full_f[:4] += model_f
    expected_full_f[:2] -= subset_f
    np.testing.assert_allclose(forces, expected_full_f, atol=1e-5)
    with pytest.raises(ValueError, match="physical atoms"):
        create_mixed_system(topology, system, [0, 4], QuadraticCalculator())


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("link_mode", ["fixed", "scaled"])
@pytest.mark.parametrize("method", ["oniom", "qmmm"])
def test_native_and_backport_energy_force_and_mapping_parity(periodic, link_mode, method):
    topology, system, positions, links, _ = fixture_system(2, periodic)
    reasons = _native_reasons(topology, system, links, False)
    if reasons:
        pytest.skip("Native OpenMM-ML unavailable: " + "; ".join(reasons))
    results = [create_mixed_system(topology, system, [0, 1], QuadraticCalculator(),
                                  implementation=route, link_mode=link_mode, method=method)
               for route in ("native", "backport")]
    evaluations = [evaluate(result["system"], np.vstack([positions, np.zeros((2, 3))])) for result in results]
    assert results[0]["implementation"] == "openmmml-native"
    assert results[0]["oldToNew"] == results[1]["oldToNew"]
    for actual, expected in zip(evaluations[0], evaluations[1]):
        np.testing.assert_allclose(actual, expected, atol=1e-10)


def test_native_known_pme_cap_case_fails_explicitly_and_auto_records_reason():
    topology, system, _, _, _ = fixture_system(1)
    with pytest.raises(ValueError, match="PME subtraction"):
        create_mixed_system(topology, system, [0, 1], QuadraticCalculator(), spin=2,
                            ml_long_range=True, implementation="native")
    result = create_mixed_system(topology, system, [0, 1], QuadraticCalculator(), spin=2,
                                 ml_long_range=True)
    assert result["implementation"] == "openmmml-backport"
    assert any("PME subtraction" in r for r in result["provenance"]["fallback_reasons"])


class FakeState:
    def __init__(self, positions, box):
        self.positions, self.box = np.asarray(positions), np.asarray(box)

    def getPositions(self, asNumpy=False):
        return self.positions*unit.angstrom

    def getPeriodicBoxVectors(self, asNumpy=False):
        return self.box*unit.angstrom


def test_isolated_callback_receives_current_box_and_translates_selected_atoms():
    atoms = Atoms("C2", calculator=QuadraticCalculator(), pbc=False)
    atoms.info.update(charge=0, spin=1)
    seen = []

    def translate(positions, box):
        seen.append(box.copy())
        result = positions.copy()
        result[1] -= box[0]
        return result

    callback = _ASECallback(atoms, [0, 2], 3, False, True, translate)
    for size in (20., 24.):
        box = np.diag([size, size, size])
        energy, forces = callback(FakeState([[1., 0, 0], [8, 0, 0], [size+2, 0, 0]], box))
        assert energy == pytest.approx(0.5*17*(0.1**2+0.2**2))
        np.testing.assert_allclose(forces[:, 0], [-1.7, 0, -3.4])
        np.testing.assert_allclose(atoms.cell.array, box)
        np.testing.assert_allclose(seen[-1], box)
        assert not atoms.pbc.any()
        assert atoms.info == {"charge": 0, "spin": 1}


@pytest.mark.parametrize("periodic", [False, True])
def test_pure_ml_builds_without_mm_and_uses_topology_pbc(periodic):
    topology = app.Topology()
    residue = topology.addResidue("C2", topology.addChain())
    for _ in range(2):
        topology.addAtom("C", app.element.carbon, residue)
    if periodic:
        topology.setPeriodicBoxVectors((mm.Vec3(2, 0, 0), mm.Vec3(0, 2, 0), mm.Vec3(0, 0, 2)))
    result = create_ml_system(topology, QuadraticCalculator(), force_group=31)
    system = result["system"]
    assert result["oldToNew"] == [0, 1]
    assert system.getNumParticles() == 2
    assert system.getNumConstraints() == 0
    assert not any(isinstance(f, mm.NonbondedForce) for f in system.getForces())
    python_force = next(f for f in system.getForces() if isinstance(f, mm.PythonForce))
    assert python_force.usesPeriodicBoundaryConditions() is periodic
    assert python_force.getForceGroup() == 31
    energy, forces, _ = evaluate(system, np.array([[0.1, 0, 0], [0.2, 0, 0]]))
    assert energy == pytest.approx(0.5*17*(0.1**2+0.2**2))
    np.testing.assert_allclose(forces[:, 0], [-1.7, -3.4])


def test_pure_ml_rejects_elementless_sites_without_changing_topology():
    topology = app.Topology()
    residue = topology.addResidue("SITE", topology.addChain())
    topology.addAtom("EP", None, residue)
    with pytest.raises(ValueError, match="elements defined"):
        create_ml_system(topology, QuadraticCalculator())
    assert topology.getNumAtoms() == 1


def test_potential_registry_is_not_modified():
    from openmmml import MLPotential
    factories = copy.copy(MLPotential._implFactories)
    topology, system, _, _, _ = fixture_system(0, False)
    create_mixed_system(topology, system, [0, 1], QuadraticCalculator(), implementation="backport")
    create_ml_system(topology, QuadraticCalculator())
    assert MLPotential._implFactories == factories
