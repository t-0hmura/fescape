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
