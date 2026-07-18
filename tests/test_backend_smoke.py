"""GPU/ML smoke for the ML backends — self-contained, no external data. Skipped in CI (no ML stack).

Each installed backend is built through ``fescout.backends.build_ase_calculator`` and exercised on a tiny
molecule to confirm two things the CPU logic tests can't:

  1. the ASE calculator returns FINITE energy + forces through the ASE interface fescout's ML PythonForce will
     driven by (``get_potential_energy`` / ``get_forces`` on an ``ase.Atoms``), and
  2. the model actually CONSUMES ``atoms.info['charge'/'spin']`` — energy at charge 0 differs from the same
     geometry at a different charge. fescout's ML PythonForce writes exactly these keys onto atoms.info each step, so if a
     backend ignored them every "charged active site is in-domain" claim would be false (the whole reason to
     move off neutral-organic MACE-OFF).

Run on a GPU node in the backend's env, e.g. ``conda activate swarmfes && pytest tests/test_backend_smoke.py``.
The full ML/MM + MM-only pipeline on a real solvated system is the CM/BezA end-to-end job, not this unit smoke.
"""
import numpy as np
import pytest

from fescout.backends import build_ase_calculator

# (mlip, import name to gate on)
_BACKENDS = [("mace", "mace.calculators"), ("uma", "fairchem.core"), ("orb", "orb_models.forcefield")]


def _water():
    """A tiny neutral H2O (even electron count, so charge 0 and -2 are both closed-shell singlets)."""
    from ase import Atoms
    return Atoms("OHH", positions=[[0.0, 0.0, 0.0], [0.758, 0.587, 0.0], [-0.758, 0.587, 0.0]])


def _energy(calc, atoms, charge, spin):
    a = atoms.copy()
    a.info["charge"] = int(charge)
    a.info["spin"] = int(spin)
    a.calc = calc
    # Force a recompute: an ASE calculator's result cache keys on positions/numbers/cell, NOT atoms.info, so
    # comparing two identical geometries at different charges would silently return the cached energy (ORB's
    # ORBCalculator caches this way; MACE/UMA happen not to). In real MD the positions change every step, so
    # the constant charge is always re-read — this reset only matters for this same-geometry charge probe.
    if hasattr(calc, "reset"):
        calc.reset()
    return float(a.get_potential_energy()), np.asarray(a.get_forces(), dtype=float)


@pytest.mark.parametrize("mlip,lib", _BACKENDS)
def test_backend_energy_forces_finite_and_charge_sensitive(mlip, lib):
    pytest.importorskip(lib, reason=f"{mlip} backend not installed in this env")
    calc = build_ase_calculator(mlip)   # backend default model + default precision

    e0, f0 = _energy(calc, _water(), charge=0, spin=1)
    assert np.isfinite(e0), f"{mlip}: non-finite energy at charge 0"
    assert f0.shape == (3, 3) and np.all(np.isfinite(f0)), f"{mlip}: non-finite forces at charge 0"

    # charge must reach the model: same geometry, charge -2 (kept a closed-shell singlet) -> different energy
    e2, _ = _energy(calc, _water(), charge=-2, spin=1)
    assert np.isfinite(e2), f"{mlip}: non-finite energy at charge -2"
    assert abs(e2 - e0) > 1e-6, (
        f"{mlip}: energy is identical at charge 0 and -2 ({e0:.6f} eV) -> the model is NOT reading "
        f"atoms.info['charge']; charged active sites would be out of domain"
    )


def test_mm_backend_has_no_calculator():
    # 'mm' is a pure-MM run: there is no ML calculator to build (validated without any ML stack).
    with pytest.raises(ValueError):
        build_ase_calculator("mm")


def test_link_atom_force_redistribution_finite_difference():
    """Phase-2 link-H has NO parity oracle (openmm-ml has no link atoms), so finite difference IS the
    validator. Minimal synthetic cut that exercises the link-H path: ethane, ML = {C1 + its 3 H}, cut the
    C1-C2 bond -> one link-H on C1 (capped subsystem = CH4). Isolate build_ml_force's PythonForce (a System
    with NO MM forces) at fp64/double and FD the energy against the returned force at the two atoms whose
    force depends on the redistribution: C1 (ML frontier) and C2 (MM frontier, force is purely g*F_H)."""
    pytest.importorskip("mace.calculators", reason="mace backend not installed in this env")
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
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

    calc = build_ase_calculator("mace", precision="fp64")
    system = mm.System()
    for _ in range(8):
        system.addParticle(12.0)
    system.addForce(build_ml_force(top, ML, calc, charge=0, spin=1))
    ctx = mm.Context(system, mm.VerletIntegrator(1 * unit.femtoseconds),
                     mm.Platform.getPlatformByName("CPU"))

    def ef(p):
        ctx.setPositions(p * 0.1)   # A -> nm
        st = ctx.getState(getEnergy=True, getForces=True)
        return (st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole),
                np.array(st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)))

    _, f0 = ef(pos)
    # The (1-g)+g=1 split conserves the link force, so the returned forces sum to the raw calc's own net
    # (~0 for a translation-invariant MLIP). Threshold is relative to the force scale (MACE's own force-sum
    # residual grows with |F| on a strained geometry); a sign flip in the split would leave net ~ g*|F_H|.
    assert np.abs(f0.sum(axis=0)).max() < 1e-4 * np.abs(f0).max(), "link-H split must conserve net force (~0)"

    d = 1e-4
    for ai in (0, 1):   # C1 (ML frontier), C2 (MM frontier)
        for k in range(3):
            pp = pos.copy(); pp[ai, k] += d
            pm = pos.copy(); pm[ai, k] -= d
            f_fd = -(ef(pp)[0] - ef(pm)[0]) / (2 * d * 0.1)
            assert abs(f0[ai, k] - f_fd) < 1e-2 * abs(f0).max() + 1e-3, (
                f"atom {ai} dim {k}: analytic {f0[ai, k]:.4f} vs FD {f_fd:.4f} — link-H redistribution wrong"
            )
