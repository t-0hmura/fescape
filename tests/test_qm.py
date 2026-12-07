"""gpu4pyscf QM options, density extrapolation and electrostatic-embedding plumbing (CPU only)."""
import numpy as np
import pytest

from fescape.qm import (DFT_KW, _aspc_coefficients, _DensityHistory, _exact_exchange, _nvrtc_mismatch,
                        check_periodic_dft, minimum_image, nearest_lattice_image_distance, resolve_dft_options,
                        split_func_basis)


def test_func_basis_default_and_split():
    assert split_func_basis(None) == ("wb97m-v", "def2-svp")
    assert split_func_basis(" b3lyp / 6-31g* ") == ("b3lyp", "6-31g*")
    with pytest.raises(ValueError, match="functional/basis"):
        split_func_basis("wb97m-v")


def test_dft_options_merge_and_reject():
    assert resolve_dft_options(None) == DFT_KW
    assert resolve_dft_options({"conv_tol": 1e-9})["conv_tol"] == 1e-9
    assert DFT_KW["density_fit"] == "auto" and DFT_KW["multigrid"] is True
    assert resolve_dft_options({"density_fit": False, "multigrid": False})["density_fit"] is False
    for bad in ({"conv_tol": 0}, {"density_fit": 1}, {"density_fit": "yes"}, {"multigrid": "auto"},
                {"dm_extrapolation": "linear"},
                {"mm_charges": "smeared"}, {"rcut_hcore_ang": -1}, {"rcut_ewald_ang": "auto"},
                {"grid_level": True}, {"unknown": 1}):
        with pytest.raises(ValueError):
            resolve_dft_options(bad)


def test_dft_solvent_options():
    assert DFT_KW["solvent"] is None and DFT_KW["solvent_model"] == "smd"
    opt = resolve_dft_options({"solvent": "water", "solvent_model": "pcm"})
    assert (opt["solvent"], opt["solvent_model"]) == ("water", "pcm")
    for bad in ({"solvent": 80.0}, {"solvent_model": "cosmo"}, {"solvent_model": None}):
        with pytest.raises(ValueError, match="solvent"):
            resolve_dft_options(bad)


def test_periodic_dft_needs_explicit_functional_without_vv10_or_solvent():
    for model in (None, "", "auto"):
        with pytest.raises(ValueError, match="explicit engine.ml_model"):
            check_periodic_dft(model, None)
    pytest.importorskip("pyscf")
    check_periodic_dft("pbe/gth-dzvp", {"pseudo": "gth-pbe"})
    check_periodic_dft("hf/def2-svp", None)
    for model in ("wb97m-v/def2-svp", "b97m-v/def2-svp"):
        with pytest.raises(ValueError, match="VV10"):
            check_periodic_dft(model, None)
    for model in ("wb97x-d3bj/def2-svp", "b3lyp-d3bj/def2-svp"):
        with pytest.raises(ValueError, match="dispersion"):
            check_periodic_dft(model, None)
    with pytest.raises(ValueError, match="solvent"):
        check_periodic_dft("pbe/gth-dzvp", {"solvent": "water"})


def test_periodic_density_fitting_default_follows_exact_exchange():
    pytest.importorskip("pyscf")
    for xc in ("hf", "pbe0", "b3lyp", "wb97x", "hse06"):
        assert _exact_exchange(xc)
    for xc in ("lda", "pbe", "blyp", "r2scan"):
        assert not _exact_exchange(xc)


def test_nvrtc_of_another_cuda_major_is_reported():
    assert _nvrtc_mismatch(13020, (13, 5)) is None
    assert _nvrtc_mismatch(12090, (12, 9)) is None
    message = _nvrtc_mismatch(13020, (12, 9))
    assert "CUDA 13" in message and "NVRTC 12.9" in message and "qm-cuda12" in message

def test_aspc_weights_are_kolafa_k2_and_exact_for_linear_density():
    weights = _aspc_coefficients()
    assert np.allclose(weights, [2.8, -2.8, 1.2, -0.2])
    history = _DensityHistory("aspc", 0.5)
    positions = np.zeros((2, 3))
    for step in range(4):
        history.push("k", positions, np.full((3, 3), 1.0 + 0.25 * step))
    assert np.allclose(history.predict("k", positions), 2.0)


def test_density_history_keeps_rigid_translation_and_resets_on_jump():
    history = _DensityHistory("previous", 0.5)
    positions = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    history.push("k", positions, np.eye(2))
    assert np.allclose(history.predict("k", positions + 30.0), np.eye(2))
    assert history.predict("other", positions) is None
    moved = positions.copy()
    moved[1, 0] += 2.0
    assert history.predict("k", moved) is None
    assert history.predict("k", positions) is None  # the jump cleared the history
    assert _DensityHistory("none", 0.5).predict("k", positions) is None


def test_minimum_image_triclinic_and_image_distance():
    a = 30.0
    box = np.array([[a, 0, 0], [a / 3, 2 * np.sqrt(2) * a / 3, 0], [-a / 3, np.sqrt(2) * a / 3, np.sqrt(6) * a / 3]])
    rng = np.random.default_rng(1)
    vectors = rng.uniform(-60, 60, size=(50, 3))
    reduced = minimum_image(vectors, box)
    shifts = np.linalg.solve(box.T, (vectors - reduced).T).T
    assert np.allclose(shifts, np.round(shifts))
    cubic = np.eye(3) * 20.0
    qm = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    assert nearest_lattice_image_distance(qm, cubic) == pytest.approx(18.5)


mm = pytest.importorskip("openmm")
pytest.importorskip("openmmml")
from openmm import app, unit  # noqa: E402

from fescape.openmmml_adapter import create_mixed_system  # noqa: E402


class FakeQM:
    """Translation-invariant QM/MM stand-in: E = k/2 sum_ij q_j |r_i - R_j|^2 + c/2 sum_ii' |r_i - r_i'|^2."""

    def __init__(self, k=0.01, c=0.02):
        self.options = resolve_dft_options({"mm_charges": "point"})
        self.k, self.c = k, c
        self.calls = []

    def electrostatic(self, numbers, qm, charge, multiplicity, mm, mm_charges, mm_radii, box, rcut, rcut_ewald):
        bohr = 0.529177210903
        self.calls.append(dict(qm=np.array(qm), mm=np.array(mm), charges=np.array(mm_charges), rcut=rcut))
        d = qm[:, None, :] - mm[None, :, :]
        pair = qm[:, None, :] - qm[None, :, :]
        energy = 0.5 * self.k * np.sum(mm_charges[None, :, None] * d ** 2) + 0.25 * self.c * np.sum(pair ** 2)
        grad_qm = self.k * np.sum(mm_charges[None, :, None] * d, axis=1) + self.c * np.sum(pair, axis=1)
        grad_mm = -self.k * np.sum(mm_charges[None, :, None] * d, axis=0)
        return energy, grad_qm * bohr, grad_mm * bohr  # Hartree, Hartree/Bohr (positions in Angstrom)


def chain_system():
    """Q0-Q1 | M2(-M3,-M4 same residue; -M5 other residue); M6 an isolated MM ion."""
    topology = app.Topology()
    chain = topology.addChain()
    res_a = topology.addResidue("AAA", chain)
    res_b = topology.addResidue("BBB", chain)
    atoms = [topology.addAtom(f"C{i}", app.element.carbon, res_a) for i in range(5)]
    atoms.append(topology.addAtom("C5", app.element.carbon, res_b))
    atoms.append(topology.addAtom("NA", app.element.sodium, res_b))
    bonds = [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)]
    for a, b in bonds:
        topology.addBond(atoms[a], atoms[b])
    charges = [0.1, -0.2, 0.3, -0.1, 0.05, -0.15, 1.0]
    system = mm.System()
    nonbonded = mm.NonbondedForce()
    for q in charges:
        system.addParticle(12.0)
        nonbonded.addParticle(q, 0.3, 0.4)
    nonbonded.createExceptionsFromBonds(bonds, 0.5, 0.5)
    box = [mm.Vec3(2.2, 0, 0), mm.Vec3(0, 2.4, 0), mm.Vec3(0, 0, 2.6)]
    system.setDefaultPeriodicBoxVectors(*box)
    nonbonded.setNonbondedMethod(mm.NonbondedForce.PME)
    nonbonded.setCutoffDistance(0.9)
    system.addForce(nonbonded)
    bond = mm.HarmonicBondForce()
    for a, b in bonds:
        bond.addBond(a, b, 0.15, 1000.0)
    system.addForce(bond)
    topology.setPeriodicBoxVectors(box)
    positions = np.array([[0.30, 0.30, 0.30], [0.45, 0.32, 0.31], [0.60, 0.35, 0.30],
                          [0.66, 0.48, 0.33], [0.70, 0.25, 0.28], [0.85, 0.22, 0.30], [1.90, 2.10, 0.10]])
    return topology, system, positions, charges


@pytest.mark.parametrize("method", ["qmmm", "oniom"])
def test_electrostatic_embedding_moves_charges_and_maps_forces(method):
    topology, system, positions, charges = chain_system()
    fake = FakeQM()
    result = create_mixed_system(topology, system, [0, 1], fake, 0, 2, method=method,
                                 embedding="electrostatic", implementation="backport", force_group=31)
    new_system = result["system"]
    nonbonded = [f for f in new_system.getForces() if isinstance(f, mm.NonbondedForce)][0]
    q = np.array([nonbonded.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge)
                  for i in range(new_system.getNumParticles())])
    # QM atoms and cap carry no MM charge; M1 (atom 2) is zero and shared with atoms 3, 4 of its residue.
    assert np.allclose(q[[0, 1, 2]], 0.0) and np.allclose(q[7:], 0.0)
    assert q[3] == pytest.approx(-0.1 + 0.15) and q[4] == pytest.approx(0.05 + 0.15)
    assert q[5] == pytest.approx(-0.15) and q[6] == pytest.approx(1.0)
    assert np.sum(q[2:7]) == pytest.approx(np.sum(charges[2:]))
    # Exceptions keep their original scaling with the new charges: 2-4-5 is a 1-3 (excluded) pair,
    # 3-4 a 1-3 pair, 1-3 a 1-3 pair; 0-3 is a 1-4 pair (scaled 0.5) whose QM charge vanished.
    for k in range(nonbonded.getNumExceptions()):
        i, j, product, _, _ = nonbonded.getExceptionParameters(k)
        product = product.value_in_unit(unit.elementary_charge ** 2)
        if {i, j} == {3, 5}:
            assert product == pytest.approx(0.5 * q[3] * q[5])
        if 0 in (i, j) or 1 in (i, j):
            assert product == 0.0
    info = result["provenance"]["electrostatic"]
    (shift,) = info["boundary_charge_shifts"]
    assert shift["m1"] == 2 and shift["receivers"] == [3, 4] and shift["same_residue"]
    assert shift["charge"] == pytest.approx(0.3)
    assert info["mm_charge_count"] == 4 and result["provenance"]["embedding"] == "electrostatic"

    # Full-system energy/force consistency through OpenMM (cap forces go to Q1 and M1).
    integrator = mm.VerletIntegrator(0.0005)
    context = mm.Context(new_system, integrator, mm.Platform.getPlatformByName("Reference"))
    full = np.zeros((new_system.getNumParticles(), 3))
    full[:7] = positions

    def energy_forces(x):
        context.setPositions(x * unit.nanometer)
        context.computeVirtualSites()
        state = context.getState(getEnergy=True, getForces=True, groups={31})
        return (state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer))

    _, forces = energy_forces(full)
    assert fake.calls[-1]["mm"].shape == (4, 3) and fake.calls[-1]["qm"].shape == (3, 3)
    h = 1e-5
    for atom in (0, 1, 2, 3, 6):
        for axis in range(3):
            plus, minus = full.copy(), full.copy()
            plus[atom, axis] += h
            minus[atom, axis] -= h
            numeric = -(energy_forces(plus)[0] - energy_forces(minus)[0]) / (2 * h)
            assert forces[atom, axis] == pytest.approx(numeric, rel=1e-5, abs=1e-6)


def test_electrostatic_callback_uses_nearest_mm_image():
    topology, system, positions, _ = chain_system()
    fake = FakeQM()
    result = create_mixed_system(topology, system, [0, 1], fake, 0, 2, method="qmmm",
                                 embedding="electrostatic", implementation="backport", force_group=31)
    context = mm.Context(result["system"], mm.VerletIntegrator(0.0005), mm.Platform.getPlatformByName("Reference"))
    full = np.zeros((result["system"].getNumParticles(), 3))
    full[:7] = positions
    context.setPositions(full * unit.nanometer)
    context.computeVirtualSites()
    context.getState(getForces=True, groups={31})
    call = fake.calls[-1]
    centre = call["qm"].mean(axis=0)
    box = np.diag([22.0, 24.0, 26.0])
    assert np.all(np.abs(np.linalg.solve(box.T, (call["mm"] - centre).T)) <= 0.5 + 1e-12)
    assert call["rcut"] == pytest.approx(12.0)  # auto: at least 12 A for a small QM region


def test_electrostatic_embedding_rejects_mlip_and_long_range():
    topology, system, _, _ = chain_system()

    class NotQM:
        pass

    with pytest.raises(ValueError, match="gpu4pyscf"):
        create_mixed_system(topology, system, [0, 1], NotQM(), embedding="electrostatic")
    with pytest.raises(ValueError, match="ml_long_range"):
        create_mixed_system(topology, system, [0, 1], FakeQM(), method="qmmm", ml_long_range=True,
                            embedding="electrostatic")
