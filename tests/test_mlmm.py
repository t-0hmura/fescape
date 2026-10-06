"""CPU/CI logic tests for the ML/MM engine boundary + link-atom helpers (fescape.mlmm).

These need no OpenMM / ASE / ML stack: ``find_boundary_bonds`` runs on a duck-typed topology and
``_validate_charge_spin`` is pure arithmetic. The g-factor + the finite-difference force check that actually
validate the link-H redistribution live in tests/test_backend_smoke.py (they need ASE / a real MLIP)."""
import pytest

from fescape.mlmm import (
    find_boundary_bonds,
    _require_finite_component,
    _require_openmm_force_range,
    _validate_charge_spin,
)


class _Atom:
    def __init__(self, index):
        self.index = index


class _Topology:
    """Minimal stand-in for an OpenMM Topology: only ``bonds()`` is used by find_boundary_bonds."""
    def __init__(self, bonds):
        self._bonds = bonds

    def bonds(self):
        for i, j in self._bonds:
            yield _Atom(i), _Atom(j)


def test_find_boundary_bonds_returns_ml_then_mm():
    # ethane-like: C0-C1 with 3 H each; ML = {C0 + its H} -> the C0-C1 bond crosses the boundary.
    bonds = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 5), (1, 6), (1, 7)]
    ml = [0, 2, 3, 4]
    assert find_boundary_bonds(_Topology(bonds), ml) == [(0, 1)]  # (ml_atom, mm_atom) orientation


def test_find_boundary_bonds_orientation_independent_of_bond_order():
    # the crossing bond is stored MM-first in the topology -> still returned as (ml, mm).
    bonds = [(1, 0), (0, 2), (1, 3)]
    assert find_boundary_bonds(_Topology(bonds), [0, 2]) == [(0, 1)]


def test_find_boundary_bonds_whole_molecule_has_none():
    # ML = the entire molecule -> no bond crosses the boundary (Phase-1 whole-molecule case).
    bonds = [(0, 1), (0, 2), (0, 3)]
    assert find_boundary_bonds(_Topology(bonds), [0, 1, 2, 3]) == []


def test_find_boundary_bonds_multiple_cuts():
    # two separate cuts -> two link atoms.
    bonds = [(0, 10), (1, 11), (0, 1)]
    got = find_boundary_bonds(_Topology(bonds), [0, 1])
    assert sorted(got) == [(0, 10), (1, 11)]


def test_validate_charge_spin_accepts_consistent():
    # CH4-like capped subsystem: C + 3 real H + 1 link-H = 10 electrons, charge 0, singlet -> OK.
    _validate_charge_spin([6, 1, 1, 1, 1], charge=0, multiplicity=1)  # must not raise


def test_validate_charge_spin_rejects_bad_parity():
    # 9 electrons (odd) as a singlet is impossible -> must raise with an actionable message.
    with pytest.raises(ValueError, match="electron count"):
        _validate_charge_spin([6, 1, 1, 1], charge=0, multiplicity=1)


def test_validate_charge_spin_odd_link_flips_parity():
    # even-electron bare region + one link-H (Z=1) -> odd electrons: singlet raises, doublet is accepted.
    bare = [6, 6, 1, 1, 1, 1]  # 16 electrons, even -> valid singlet on its own
    _validate_charge_spin(bare, charge=0, multiplicity=1)
    with pytest.raises(ValueError):
        _validate_charge_spin(bare + [1], charge=0, multiplicity=1)  # +1 link-H -> 17 e, singlet impossible
    _validate_charge_spin(bare + [1], charge=0, multiplicity=2)      # doublet is consistent


def test_validate_charge_spin_multiplicity_exceeding_electrons():
    # cannot have more unpaired electrons than electrons.
    with pytest.raises(ValueError):
        _validate_charge_spin([1], charge=0, multiplicity=4)


def test_require_finite_component_names_the_first_bad_component():
    import numpy as np

    _require_finite_component("E_ML forces", np.zeros((2, 3)), evaluation=4)
    with pytest.raises(FloatingPointError, match=r"evaluation 5: E_MM_model forces.*\[1, 2\]"):
        bad = np.zeros((2, 3))
        bad[1, 2] = np.nan
        _require_finite_component("E_MM_model forces", bad, evaluation=5)


def test_require_openmm_force_range_names_global_particle_and_axis():
    import numpy as np

    safe = np.zeros((2, 3))
    safe[1, 2] = float(2**31) - 1.0
    _require_openmm_force_range(
        "E_MM_model forces", safe, evaluation=8, particle_indices=np.array([17, 4413]))
    unsafe = safe.copy()
    unsafe[1, 1] = float(2**31)
    with pytest.raises(
            FloatingPointError,
            match=r"evaluation 9: E_MM_model forces.*particle=4413, axis=y.*atom=GPP284/H7.*singular/overlap"):
        _require_openmm_force_range(
            "E_MM_model forces", unsafe, evaluation=9, particle_indices=np.array([17, 4413]),
            particle_labels={4413: "GPP284/H7"})


def test_g_factor_scaled_placement():
    pytest.importorskip("ase")   # covalent radii table; not installed in the thin CI env
    from fescape.mlmm import _g_factor
    # g = (CR(ML)+CR(H)) / (CR(ML)+CR(MM)); places r_H between r_ML (g->0) and r_MM (g->1).
    g_cc = _g_factor(6, 6)                      # C-C boundary
    assert 0.0 < g_cc < 1.0
    # a heavier (larger-radius) MM partner pulls the link-H closer to the ML atom -> smaller g.
    assert _g_factor(6, 16) < g_cc < _g_factor(6, 1)  # S vs C vs H as the MM partner


# --- carve_mm_system + link-H on the real code path, no MLIP (openmm/ase only -> a conda CI job) ---

def test_carve_mm_system_removes_ml_internal_keeps_boundary():
    mm = pytest.importorskip("openmm")
    from fescape.mlmm import carve_mm_system
    system = mm.System()
    for _ in range(4):
        system.addParticle(12.0)
    bond = mm.HarmonicBondForce()
    bond.addBond(0, 1, 0.15, 1000.0)   # ML-ML (both in ML) -> must be removed
    bond.addBond(1, 2, 0.15, 1000.0)   # boundary (1 ML, 2 MM) -> must be kept (part of E_ML-MM)
    system.addForce(bond)
    nb = mm.NonbondedForce()
    for _ in range(4):
        nb.addParticle(0.1, 0.3, 0.5)
    system.addForce(nb)

    carved = carve_mm_system(system, [0, 1])   # ML = {0, 1}
    hb = next(f for f in carved.getForces() if isinstance(f, mm.HarmonicBondForce))
    bonds = {tuple(sorted(hb.getBondParameters(k)[:2])) for k in range(hb.getNumBonds())}
    assert (0, 1) not in bonds and (1, 2) in bonds
    nbf = next(f for f in carved.getForces() if isinstance(f, mm.NonbondedForce))
    exc = {tuple(sorted(nbf.getExceptionParameters(k)[:2])) for k in range(nbf.getNumExceptions())}
    assert (0, 1) in exc                        # ML-ML nonbonded excluded (supplied by the ML potential)


def test_carve_excludes_all_ml_pairs_independent_of_starting_geometry():
    """The ML/MM partition is topological, not selected once from the initial pair distances.

    A geometry-dependent pair set would change meaning as atoms move during MD: initially-near pairs that
    separate would lose their interaction, while initially-far pairs that approach would be double counted.
    """
    mm = pytest.importorskip("openmm")
    from fescape.mlmm import carve_mm_system
    system = mm.System()
    for _ in range(3):
        system.addParticle(12.0)
    nb = mm.NonbondedForce()
    for _ in range(3):
        nb.addParticle(0.1, 0.3, 0.5)
    system.addForce(nb)
    carved = carve_mm_system(system, [0, 1, 2])
    nbf = next(f for f in carved.getForces() if isinstance(f, mm.NonbondedForce))
    exc = {tuple(sorted(nbf.getExceptionParameters(k)[:2])) for k in range(nbf.getNumExceptions())}
    assert {(0, 1), (0, 2), (1, 2)} <= exc


def test_carve_preserves_existing_exception_periodic_policy():
    """Adding ML exclusions must not change how unrelated MM 1-4 exceptions cross the box."""
    mm = pytest.importorskip("openmm")
    from fescape.mlmm import carve_mm_system

    system = mm.System()
    for _ in range(3):
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors(
        mm.Vec3(3.0, 0.0, 0.0), mm.Vec3(0.0, 3.0, 0.0), mm.Vec3(0.0, 0.0, 3.0))
    nb = mm.NonbondedForce()
    nb.setNonbondedMethod(mm.NonbondedForce.PME)
    nb.setCutoffDistance(1.0)
    for _ in range(3):
        nb.addParticle(0.1, 0.3, 0.5)
    system.addForce(nb)

    carved = carve_mm_system(system, [0, 1])
    nbf = next(f for f in carved.getForces() if isinstance(f, mm.NonbondedForce))
    assert not nbf.getExceptionsUsePeriodicBoundaryConditions()


def test_link_h_force_redistribution_fd_with_stub_calc():
    """Same finite-difference validator as the MACE smoke, but with a plain ASE Lennard-Jones calculator so
    it runs with only openmm+ase (a conda CI job) — the Jacobian split is calc-independent."""
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    import numpy as np
    from ase.calculators.lj import LennardJones
    from openmm import unit
    from fescape.mlmm import build_ml_force, find_boundary_bonds

    top = app.Topology()
    res = top.addResidue("ETH", top.addChain())
    C, H = app.element.carbon, app.element.hydrogen
    c1 = top.addAtom("C1", C, res); c2 = top.addAtom("C2", C, res)
    hs = [top.addAtom(f"H{i}", H, res) for i in range(6)]
    top.addBond(c1, c2)
    for a in hs[:3]:
        top.addBond(c1, a)
    for a in hs[3:]:
        top.addBond(c2, a)
    pos = np.array([[0, 0, 0], [1.53, 0, 0], [-0.36, 1.03, 0], [-0.36, -0.51, 0.89],
                    [-0.36, -0.51, -0.89], [1.89, -1.03, 0], [1.89, 0.51, 0.89],
                    [1.89, 0.51, -0.89]], dtype=float)
    ML = [0, 2, 3, 4]
    assert find_boundary_bonds(top, ML) == [(0, 1)]

    system = mm.System()
    for _ in range(8):
        system.addParticle(12.0)
    diagnostics = {}
    system.addForce(build_ml_force(
        top, ML, LennardJones(), charge=0, spin=1, diagnostics=diagnostics))
    ctx = mm.Context(system, mm.VerletIntegrator(1 * unit.femtoseconds),
                     mm.Platform.getPlatformByName("CPU"))

    def ef(p):
        ctx.setPositions(p * 0.1)
        st = ctx.getState(getEnergy=True, getForces=True)
        return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))

    _, f0 = ef(pos)
    assert diagnostics["mode"] == "symbolic"
    assert diagnostics["f_ml_kjmol_nm"].shape == (len(ML) + 1, 3)  # one link-H
    assert diagnostics["correction_forces_kjmol_nm"].shape == (8, 3)
    assert np.abs(f0.sum(axis=0)).max() < 1e-4 * (np.abs(f0).max() + 1.0)   # net force conserved
    d = 1e-4
    for ai in (0, 1):   # C1 (ML frontier) + C2 (MM frontier, force is purely the link-H redistribution)
        for k in range(3):
            pp = pos.copy(); pp[ai, k] += d
            pm = pos.copy(); pm[ai, k] -= d
            f_fd = -(ef(pp)[0] - ef(pm)[0]) / (2 * d * 0.1)
            assert abs(f0[ai, k] - f_fd) < 1e-2 * abs(f0).max() + 1e-3


def _ethane_oniom_fixture(tmp_path):
    """Build an ethane topology + a matching Amber prmtop on disk (self-contained, no external fixture),
    and slice it the way build_oniom_force does. ML = C1 + its 3 H's; the C1--C2 bond is the ML/MM cut
    (one link-H). A distorted C1--H bond makes E_MM^model non-trivial so the subtractive term is visible."""
    import numpy as np
    import openmm as mm
    import openmm.app as app
    import parmed as pmd

    top = app.Topology()
    res = top.addResidue("ETH", top.addChain())
    C, H = app.element.carbon, app.element.hydrogen
    c1 = top.addAtom("C1", C, res); c2 = top.addAtom("C2", C, res)
    hs = [top.addAtom(f"H{i}", H, res) for i in range(6)]
    top.addBond(c1, c2)
    for a in hs[:3]:
        top.addBond(c1, a)
    for a in hs[3:]:
        top.addBond(c2, a)

    sysm = mm.System()
    for _ in range(8):
        sysm.addParticle(12.0)
    bf = mm.HarmonicBondForce(); bf.addBond(0, 1, 0.153, 250000.0)
    for a in range(2, 5):
        bf.addBond(0, a, 0.109, 300000.0)
    for a in range(5, 8):
        bf.addBond(1, a, 0.109, 300000.0)
    sysm.addForce(bf)
    nb = mm.NonbondedForce(); nb.setNonbondedMethod(mm.NonbondedForce.NoCutoff)
    q = [-0.18, -0.18, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06]
    for i in range(8):
        nb.addParticle(q[i], 0.34 if i < 2 else 0.26, 0.36 if i < 2 else 0.065)
    nb.createExceptionsFromBonds([(0, 1)] + [(0, a) for a in range(2, 5)]
                                 + [(1, a) for a in range(5, 8)], 0.833, 0.5)
    sysm.addForce(nb)

    pos = np.array([[0, 0, 0], [1.53, 0, 0], [-0.36, 1.03, 0], [-0.36, -0.51, 0.89],
                    [-0.36, -0.51, -0.89], [1.89, -1.03, 0], [1.89, 0.51, 0.89],
                    [1.89, 0.51, -0.89]], dtype=float)
    pos[2] *= 1.29 / 1.09   # stretch the C1--H2 bond ~0.02 nm so E_MM^model is tens of kJ/mol, not ~0
    prm = str(tmp_path / "eth.parm7")
    pmd.openmm.load_topology(top, system=sysm, xyz=pos).save(prm, overwrite=True)
    return top, pos, prm


def test_oniom_energy_is_ml_minus_mm_model(tmp_path):
    """The literal Reference oracle is exactly E_ML^model - E_MM^model.

    Production ``method: oniom`` cancels this model-MM term while constructing the residual System; this
    component test keeps the unsimplified expression independently defined for the equivalence tests below.
    """
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    pytest.importorskip("parmed")
    import numpy as np
    from ase.calculators.lj import LennardJones
    from openmm import unit
    from fescape.mlmm import build_ml_force, build_oniom_force, mm_app_nocutoff
    import parmed as pmd

    top, pos, prm = _ethane_oniom_fixture(tmp_path)
    ML = [0, 2, 3, 4]

    def ctx_energy(force):
        s = mm.System()
        for _ in range(8):
            s.addParticle(12.0)
        s.addForce(force)
        c = mm.Context(s, mm.VerletIntegrator(1 * unit.femtoseconds),
                       mm.Platform.getPlatformByName("Reference"))
        c.setPositions(pos * 0.1)
        return c.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    e_ml = ctx_energy(build_ml_force(top, ML, LennardJones(), charge=0, spin=1))          # E_ML^model
    e_oniom = ctx_energy(build_oniom_force(top, ML, LennardJones(), prm, charge=0, spin=1))

    # E_MM^model: the ML slice at Amber level, NoCutoff (exactly what build_oniom_force subtracts)
    sub = pmd.load_file(prm)[[0, 2, 3, 4]]
    msys = sub.createSystem(nonbondedMethod=mm_app_nocutoff(), constraints=None, rigidWater=False)
    mc = mm.Context(msys, mm.VerletIntegrator(1 * unit.femtoseconds),
                    mm.Platform.getPlatformByName("Reference"))
    mc.setPositions(pos[[0, 2, 3, 4]] * 0.1)
    e_mm = mc.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)

    assert abs(e_oniom - (e_ml - e_mm)) < 1e-4          # ONIOM energy IS E_ML^model - E_MM^model
    assert e_mm > 1.0                                   # the distorted bond makes the subtracted term sizeable
    assert abs(e_oniom - e_ml) > 1.0                    # so additive coupling (no -E_MM^model) would differ


@pytest.mark.parametrize("periodic", [False, True], ids=["NoCutoff", "PME"])
def test_symbolic_oniom_matches_literal_reference_energy_and_forces(tmp_path, periodic):
    """Compare production scaled sites to the independent literal ONIOM oracle.

    Neutral cap particles leave pair forces unchanged. OpenMM's analytical LJ
    tail uses N/(N+1), so its volume-only term changes with the particle count.
    Account for that documented upstream convention without relaxing force or
    energy tolerances or disabling dispersion correction in production.
    """
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    pytest.importorskip("openmmml")
    pmd = pytest.importorskip("parmed")
    import numpy as np
    from ase.calculators.lj import LennardJones
    from openmm import unit
    from fescape.mlmm import build_oniom_force, mm_app_nocutoff
    from fescape.openmmml_adapter import create_mixed_system

    top, pos, prm = _ethane_oniom_fixture(tmp_path)
    ML = [0, 2, 3, 4]
    if periodic:
        structure = pmd.load_file(prm)
        structure.box = [30.0, 30.0, 30.0, 90.0, 90.0, 90.0]
        prm = str(tmp_path / "eth_pme.parm7")
        structure.save(prm, overwrite=True)
        top.setPeriodicBoxVectors((
            mm.Vec3(3.0, 0.0, 0.0), mm.Vec3(0.0, 3.0, 0.0), mm.Vec3(0.0, 0.0, 3.0)
        ) * unit.nanometer)

    def full_mm_system():
        structure = pmd.load_file(prm)
        if periodic:
            return structure.createSystem(
                nonbondedMethod=app.PME, nonbondedCutoff=1.0 * unit.nanometer,
                ewaldErrorTolerance=1e-7, constraints=None, rigidWater=False)
        return structure.createSystem(
            nonbondedMethod=mm_app_nocutoff(), constraints=None, rigidWater=False)

    # Unsimplified oracle: MM(real) + ML(model) - MM(model).
    literal = full_mm_system()
    literal.addForce(build_oniom_force(top, ML, LennardJones(), prm, charge=0, spin=1))
    # Production form: [MM(real) - MM(model)] constructed symbolically, then ML(model) added once.
    symbolic = create_mixed_system(top, full_mm_system(), ML, LennardJones(),
                                   method="oniom", link_mode="scaled")["system"]

    def energy_forces(system):
        context = mm.Context(
            system, mm.VerletIntegrator(1.0 * unit.femtoseconds),
            mm.Platform.getPlatformByName("Reference"))
        padded = np.zeros((system.getNumParticles(), 3))
        padded[:len(pos)] = pos*0.1
        context.setPositions(padded)
        context.computeVirtualSites()
        state = context.getState(getEnergy=True, getForces=True)
        return (
            state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
            np.asarray(state.getForces(asNumpy=True).value_in_unit(
                unit.kilojoule_per_mole / unit.nanometer))[:len(pos)],
        )

    e_literal, f_literal = energy_forces(literal)
    e_symbolic, f_symbolic = energy_forces(symbolic)
    tail_shift = 0.0
    if periodic:
        full = full_mm_system()
        with_tail = energy_forces(full)[0]
        for force in full.getForces():
            if isinstance(force, mm.NonbondedForce):
                force.setUseDispersionCorrection(False)
        tail = with_tail-energy_forces(full)[0]
        n, capped_n = len(pos), symbolic.getNumParticles()
        # OpenMM NonbondedForceImpl::calcDispersionCorrection averages over
        # N(N+1)/2 pairs and multiplies by N^2, even for neutral zero-LJ sites.
        tail_shift = tail*((capped_n/(capped_n+1))/(n/(n+1))-1)
    assert e_symbolic == pytest.approx(e_literal+tail_shift, rel=0.0, abs=1e-9)
    np.testing.assert_allclose(f_symbolic, f_literal, rtol=0.0, atol=1e-8)


def test_oniom_high_model_stays_vacuum_when_real_system_is_periodic(tmp_path):
    mm = pytest.importorskip("openmm")
    pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    pytest.importorskip("parmed")
    import numpy as np
    from ase.calculators.calculator import Calculator, all_changes
    from openmm import unit
    from fescape.mlmm import build_oniom_force

    class RecordingCalculator(Calculator):
        implemented_properties = ["energy", "forces"]

        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            seen.append((np.asarray(atoms.pbc, bool).copy(), np.asarray(atoms.cell, float).copy()))
            self.results = {"energy": 0.0, "forces": np.zeros((len(atoms), 3))}

    top, pos, prm = _ethane_oniom_fixture(tmp_path)
    top.setPeriodicBoxVectors((
        mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3)) * unit.nanometer)
    seen = []
    correction = build_oniom_force(top, [0, 2, 3, 4], RecordingCalculator(), prm, charge=0, spin=1)
    assert correction.usesPeriodicBoundaryConditions()  # live cell for imaging; ASE remains isolated
    system = mm.System()
    for _ in range(8):
        system.addParticle(12.0)
    system.addForce(correction)
    context = mm.Context(
        system, mm.VerletIntegrator(1 * unit.femtoseconds),
        mm.Platform.getPlatformByName("Reference"))
    context.setPeriodicBoxVectors(
        mm.Vec3(3, 0, 0), mm.Vec3(0, 3, 0), mm.Vec3(0, 0, 3))
    context.setPositions(pos * 0.1)
    context.getState(getEnergy=True, getForces=True)

    assert seen and not seen[-1][0].any()
    assert np.allclose(seen[-1][1], 0.0)


def test_oniom_force_matches_finite_difference(tmp_path):
    """ONIOM forces (including the link-H redistribution on the ML side only) are the exact gradient of the
    E_ML^model - E_MM^model energy. Mirrors the additive build_ml_force FD test and exercises the literal
    all-Reference oracle used to validate production symbolic cancellation."""
    mm = pytest.importorskip("openmm")
    pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    pytest.importorskip("parmed")
    import numpy as np
    from ase.calculators.lj import LennardJones
    from openmm import unit
    from fescape.mlmm import build_oniom_force

    top, pos, prm = _ethane_oniom_fixture(tmp_path)
    ML = [0, 2, 3, 4]
    system = mm.System()
    for _ in range(8):
        system.addParticle(12.0)
    correction = build_oniom_force(top, ML, LennardJones(), prm, charge=0, spin=1)
    assert correction.getForceGroup() == 31
    assert correction.getName() == "FEScape ONIOM correction"
    assert not correction.usesPeriodicBoundaryConditions()  # this fixture has no cell
    system.addForce(correction)
    ctx = mm.Context(system, mm.VerletIntegrator(1 * unit.femtoseconds),
                     mm.Platform.getPlatformByName("Reference"))

    def ef(p):
        ctx.setPositions(p * 0.1)
        st = ctx.getState(getEnergy=True, getForces=True)
        return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))

    _, f0 = ef(pos)
    d = 1e-4
    for ai in (0, 1, 2):    # C1 (ML frontier), C2 (MM frontier: force is only the link-H redistribution), H2 (ML)
        for k in range(3):
            pp = pos.copy(); pp[ai, k] += d
            pm = pos.copy(); pm[ai, k] -= d
            f_fd = -(ef(pp)[0] - ef(pm)[0]) / (2 * d * 0.1)
            assert abs(f0[ai, k] - f_fd) < 1e-2 * abs(f0).max() + 1e-3
