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
