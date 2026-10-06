"""ONIOM boundary Hamiltonian and legacy scaled compatibility through native sites."""
import numpy as np
import pytest

mm = pytest.importorskip("openmm")
pytest.importorskip("openmmml")
pytest.importorskip("ase")
from openmm import app, unit
from fescape.openmmml_adapter import create_mixed_system
from fescape.mlmm import build_ml_force, carve_mm_system
from test_openmmml_adapter import (
    PairCalculator, QuadraticCalculator, cap_oracle, electrostatics, evaluate, fixture_system,
)


@pytest.mark.parametrize("link_mode", ["fixed", "scaled"])
@pytest.mark.parametrize("num_links", [0, 1, 2])
def test_oniom_pme_and_link_forces_match_independent_oracle(link_mode, num_links):
    top, system, xyz, links, charges = fixture_system(num_links)
    full_e, full_f, _ = evaluate(system, xyz)
    sub_e, sub_f, _ = evaluate(electrostatics(charges[:2], False), xyz[:2])
    ml_e, ml_f, model = cap_oracle(xyz, links, .107, link_mode, scale=1.07/1.52)
    before = mm.XmlSerializer.serialize(system)
    result = create_mixed_system(top, system, iter([0, 1]), QuadraticCalculator(),
                                 method="oniom", link_mode=link_mode, spin=1+num_links % 2)
    e, f, padded = evaluate(result["system"], np.vstack([xyz, np.zeros((num_links, 3))]))
    expected_f = full_f+ml_f
    expected_f[:2] -= sub_f
    assert e == pytest.approx(full_e+ml_e-sub_e, abs=2e-5)
    np.testing.assert_allclose(f[:4], expected_f, rtol=2e-6, atol=2e-4)
    np.testing.assert_allclose(padded[4:], model[2:], atol=1e-12)
    assert result["provenance"]["ml_pbc"] is False
    assert result["oldToNew"] == list(range(4))
    assert mm.XmlSerializer.serialize(system) == before
    assert top.getNumAtoms() == 4


@pytest.mark.parametrize("skew", [False, True])
def test_scaled_matches_legacy_full_molecule_imaging_through_mm(skew):
    top = app.Topology()
    res = top.addResidue("CHAIN", top.addChain())
    atoms = [top.addAtom("C", app.element.carbon, res) for _ in range(5)]
    for a, b in ((0, 1), (1, 2), (2, 3)):
        top.addBond(atoms[a], atoms[b])
    # ML endpoints share a molecule through omitted MM atoms and span >L/2.
    xyz = np.array([[.1, .2, .1], [1., .2, .1], [1.9, .2, .1],
                    [2.8, .2, .1], [2.95, .4, .15]])
    system = electrostatics([0]*5, True)
    box = np.array([[3., 0, 0], [.4 if skew else 0, 3., 0], [0, .3 if skew else 0, 3.]])
    system.setDefaultPeriodicBoxVectors(*(mm.Vec3(*row) for row in box))
    top.setPeriodicBoxVectors(system.getDefaultPeriodicBoxVectors())
    selected = [0, 3, 4]
    legacy = carve_mm_system(system, selected)
    old_diag = {}
    legacy.addForce(build_ml_force(top, selected, PairCalculator(), diagnostics=old_diag))
    new_diag = {}
    result = create_mixed_system(top, system, selected, PairCalculator(), method="oniom",
                                 link_mode="scaled", diagnostics=new_diag)
    for shift in (np.zeros(3), box[1]-box[2]):
        moved = xyz.copy()
        moved[4] += shift
        old = evaluate(legacy, moved)
        new = evaluate(result["system"], np.vstack([moved, np.zeros((2, 3))]))
        assert new[0] == pytest.approx(old[0], abs=1e-8)
        np.testing.assert_allclose(new[1][:5], old[1], atol=1e-8)
        np.testing.assert_allclose(new_diag["model_positions_ang"], old_diag["model_positions_ang"], atol=1e-10)


@pytest.mark.parametrize("link_mode", ["fixed", "scaled"])
def test_multiple_links_to_one_mm_parent_keep_oniom_support(link_mode):
    top, system, xyz, _, _ = fixture_system(0, False)
    atoms = list(top.atoms())
    top.addBond(atoms[0], atoms[2])
    top.addBond(atoms[1], atoms[2])
    result = create_mixed_system(top, system, [0, 1], PairCalculator(), method="oniom", link_mode=link_mode)
    assert result["oldToNew"] == list(range(4))
    assert result["system"].getNumParticles() == result["topology"].getNumAtoms() == 6
    e, f, positions = evaluate(result["system"], np.vstack([xyz, np.zeros((2, 3))]))
    assert np.isfinite(e) and np.isfinite(f).all()
    np.testing.assert_allclose(f[:4].sum(axis=0), 0, atol=1e-8)
    for cap, ml in ((4, 0), (5, 1)):
        delta = xyz[2]-xyz[ml]
        scale = .107/np.linalg.norm(delta) if link_mode == "fixed" else 1.07/1.52
        np.testing.assert_allclose(positions[cap], xyz[ml]+scale*delta, atol=1e-12)


def test_shared_parent_rejects_changed_upstream_particle_mapping(monkeypatch):
    from fescape._vendor.openmmml import utilities
    top, system, _, _, _ = fixture_system(0, False)
    atoms = list(top.atoms())
    top.addBond(atoms[0], atoms[2])
    top.addBond(atoms[1], atoms[2])
    original = utilities.addLinkAtomSites

    def changed_mapping(*args, **kwargs):
        caps, mapping = original(*args, **kwargs)
        mapping[0], mapping[1] = mapping[1], mapping[0]
        return caps, mapping

    monkeypatch.setattr(utilities, "addLinkAtomSites", changed_mapping)
    with pytest.raises(ValueError, match="original particle indices"):
        create_mixed_system(top, system, [0, 1], PairCalculator(), method="oniom",
                            implementation="backport")
    assert system.getNumParticles() == top.getNumAtoms() == 4


def test_oniom_mm_virtual_site_is_carved_but_not_evaluated_as_an_atom():
    top, system, xyz, _, _ = fixture_system(0, False)
    top.addAtom("EP", None, list(top.residues())[0])
    system.setVirtualSite(system.addParticle(0), mm.TwoParticleAverageSite(0, 1, .5, .5))
    system.getForce(0).addParticle(.1, 1, 0)
    diag = {}
    with pytest.warns(UserWarning, match="virtual site"):
        result = create_mixed_system(top, system, [0, 1, 4], PairCalculator(),
                                     method="oniom", diagnostics=diag)
    legacy = carve_mm_system(system, [0, 1, 4])
    with pytest.warns(UserWarning, match="virtual site"):
        legacy.addForce(build_ml_force(top, [0, 1, 4], PairCalculator()))
    padded = np.vstack([xyz, np.zeros((1, 3))])
    actual, expected = evaluate(result["system"], padded), evaluate(legacy, padded)
    assert actual[0] == pytest.approx(expected[0], abs=1e-8)
    np.testing.assert_allclose(actual[1], expected[1], atol=1e-8)
    assert diag["model_positions_ang"].shape == (2, 3)
    assert result["system"].isVirtualSite(4)


def test_oniom_rejects_long_range_and_coincident_boundary():
    top, system, xyz, _, _ = fixture_system(1, False)
    with pytest.raises(ValueError, match="isolated ML model"):
        create_mixed_system(top, system, [0, 1], PairCalculator(), method="oniom", ml_long_range=True)
    result = create_mixed_system(top, system, [0, 1], PairCalculator(), method="oniom", spin=2)
    xyz[2] = xyz[0]
    with pytest.raises(Exception, match="parents coincide"):
        evaluate(result["system"], np.vstack([xyz, np.zeros((1, 3))]))


def test_default_fixed_and_optional_scaled_under_boundary_stretch():
    top, system, xyz, _, _ = fixture_system(1, False)
    for mode in ("fixed", "scaled"):
        options = {} if mode == "fixed" else {"link_mode": "scaled"}
        result = create_mixed_system(top, system, [0, 1], PairCalculator(),
                                     method="oniom", spin=2, **options)
        for length in (.152, .23):
            xyz[2] = xyz[0]+[length, 0, 0]
            _, _, positions = evaluate(result["system"], np.vstack([xyz, np.zeros((1, 3))]))
            expected = .107 if mode == "fixed" else length*1.07/1.52
            assert np.linalg.norm(positions[4]-positions[0]) == pytest.approx(expected, abs=1e-12)
        assert result["provenance"]["link_mode"] == mode


@pytest.mark.parametrize("method", ["oniom", "qmmm"])
def test_boundary_torsion_and_angles_follow_selected_method(method):
    top, system, _, _, _ = fixture_system(0, False)
    atoms = list(top.atoms())
    for a, b in ((0, 1), (1, 2), (2, 3)):
        top.addBond(atoms[a], atoms[b])
    angles = mm.HarmonicAngleForce()
    angles.addAngle(0, 1, 2, 2, 100)
    angles.addAngle(1, 2, 3, 2, 100)
    system.addForce(angles)
    torsions = mm.PeriodicTorsionForce()
    torsions.addTorsion(0, 1, 2, 3, 3, .4, 2.)
    system.addForce(torsions)
    result = create_mixed_system(top, system, [1, 2], PairCalculator(), method=method)
    ha = next(f for f in result["system"].getForces() if isinstance(f, mm.HarmonicAngleForce))
    ht = next(f for f in result["system"].getForces() if isinstance(f, mm.PeriodicTorsionForce))
    assert ha.getNumAngles() == (2 if method == "oniom" else 0)
    assert ht.getNumTorsions() == (1 if method == "oniom" else 0)
