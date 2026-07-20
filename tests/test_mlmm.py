"""CPU/CI logic tests for the ML/MM engine boundary + link-atom helpers (fescout.mlmm).

These need no OpenMM / ASE / ML stack: ``find_boundary_bonds`` runs on a duck-typed topology and
``_validate_charge_spin`` is pure arithmetic. The g-factor + the finite-difference force check that actually
validate the link-H redistribution live in tests/test_backend_smoke.py (they need ASE / a real MLIP)."""
import pytest

from fescout.mlmm import find_boundary_bonds, _validate_charge_spin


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


def test_g_factor_scaled_placement():
    pytest.importorskip("ase")   # covalent radii table; not installed in the thin CI env
    from fescout.mlmm import _g_factor
    # g = (CR(ML)+CR(H)) / (CR(ML)+CR(MM)); places r_H between r_ML (g->0) and r_MM (g->1).
    g_cc = _g_factor(6, 6)                      # C-C boundary
    assert 0.0 < g_cc < 1.0
    # a heavier (larger-radius) MM partner pulls the link-H closer to the ML atom -> smaller g.
    assert _g_factor(6, 16) < g_cc < _g_factor(6, 1)  # S vs C vs H as the MM partner


# --- carve_mm_system + link-H on the real code path, no MLIP (openmm/ase only -> a conda CI job) ---

def test_carve_mm_system_removes_ml_internal_keeps_boundary():
    mm = pytest.importorskip("openmm")
    from fescout.mlmm import carve_mm_system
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


def test_carve_ml_cutoff_keeps_beyond_receptive_field_pairs():
    """A ML-ML pair farther apart than the MLIP receptive field is NOT excluded from MM — the model returns
    zero there, so MM must keep it or the interaction vanishes from BOTH sides."""
    import numpy as np
    mm = pytest.importorskip("openmm")
    from fescout.mlmm import carve_mm_system
    system = mm.System()
    for _ in range(3):
        system.addParticle(12.0)
    nb = mm.NonbondedForce()
    for _ in range(3):
        nb.addParticle(0.1, 0.3, 0.5)
    system.addForce(nb)
    pos = np.array([[0, 0, 0], [3.0, 0, 0], [25.0, 0, 0]])   # d(0,1)=3<18; d(0,2)=25, d(1,2)=22 both >18
    carved = carve_mm_system(system, [0, 1, 2], ml_cutoff=18.0, positions_ang=pos)
    nbf = next(f for f in carved.getForces() if isinstance(f, mm.NonbondedForce))
    exc = {tuple(sorted(nbf.getExceptionParameters(k)[:2])) for k in range(nbf.getNumExceptions())}
    assert (0, 1) in exc            # within the receptive field -> excluded (the ML potential supplies it)
    assert (0, 2) not in exc and (1, 2) not in exc   # beyond it -> left to MM (would otherwise vanish)
    # ml_cutoff=None reproduces the openmm-ml behaviour (every ML-ML pair excluded)
    carved_all = carve_mm_system(system, [0, 1, 2])
    nbf2 = next(f for f in carved_all.getForces() if isinstance(f, mm.NonbondedForce))
    exc_all = {tuple(sorted(nbf2.getExceptionParameters(k)[:2])) for k in range(nbf2.getNumExceptions())}
    assert {(0, 1), (0, 2), (1, 2)} <= exc_all


def test_link_h_force_redistribution_fd_with_stub_calc():
    """Same finite-difference validator as the MACE smoke, but with a plain ASE Lennard-Jones calculator so
    it runs with only openmm+ase (a conda CI job) — the Jacobian split is calc-independent."""
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    import numpy as np
    from ase.calculators.lj import LennardJones
    from openmm import unit
    from fescout.mlmm import build_ml_force, find_boundary_bonds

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
    system.addForce(build_ml_force(top, ML, LennardJones(), charge=0, spin=1))
    ctx = mm.Context(system, mm.VerletIntegrator(1 * unit.femtoseconds),
                     mm.Platform.getPlatformByName("CPU"))

    def ef(p):
        ctx.setPositions(p * 0.1)
        st = ctx.getState(getEnergy=True, getForces=True)
        return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))

    _, f0 = ef(pos)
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
    """DEFINITION test for ``--method oniom``: the force's energy is E_ML^model - E_MM^model, which is what
    distinguishes subtractive ONIOM from the additive qmmm engine (which would report E_ML^model alone). We
    get E_ML^model from the project's own additive force (build_ml_force) and E_MM^model from the model MM
    context on the sliced prmtop, and assert the ONIOM energy equals their difference — and that the -E_MM^model
    term is not negligible, so a regression to additive coupling would fail here, not just an FD check."""
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    pytest.importorskip("parmed")
    import numpy as np
    from ase.calculators.lj import LennardJones
    from openmm import unit
    from fescout.mlmm import build_ml_force, build_oniom_force, mm_app_nocutoff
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


def test_oniom_force_matches_finite_difference(tmp_path):
    """ONIOM forces (including the link-H redistribution on the ML side only) are the exact gradient of the
    E_ML^model - E_MM^model energy. Mirrors the additive build_ml_force FD test; also exercises the shipped
    model-MM platform choice (_first_platform -> CPU), which must not degrade the double-precision result."""
    mm = pytest.importorskip("openmm")
    pytest.importorskip("openmm.app")
    pytest.importorskip("ase")
    pytest.importorskip("parmed")
    import numpy as np
    from ase.calculators.lj import LennardJones
    from openmm import unit
    from fescout.mlmm import build_oniom_force

    top, pos, prm = _ethane_oniom_fixture(tmp_path)
    ML = [0, 2, 3, 4]
    system = mm.System()
    for _ in range(8):
        system.addParticle(12.0)
    system.addForce(build_oniom_force(top, ML, LennardJones(), prm, charge=0, spin=1))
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
