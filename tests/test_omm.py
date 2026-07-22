"""Box-vector -> [a,b,c,alpha,beta,gamma] conversion and input-box extraction.

_box_from_vectors is pure numpy (no OpenMM import), so it runs on the CPU CI runner.
"""
import numpy as np
import pytest

from fescout._omm import _box_from_vectors, input_box


def test_orthorhombic_box():
    bv = np.diag([30.0, 40.0, 50.0])
    a, b, c, al, be, ga = _box_from_vectors(bv)
    assert (a, b, c) == (30.0, 40.0, 50.0)
    assert al == pytest.approx(90.0) and be == pytest.approx(90.0) and ga == pytest.approx(90.0)


def test_truncated_octahedron_angles():
    # Amber's truncated-octahedron box: equal edge lengths, angles ~109.4712206 deg.
    L = 50.0
    ang = np.radians(109.4712206)
    a = np.array([L, 0.0, 0.0])
    b = np.array([L * np.cos(ang), L * np.sin(ang), 0.0])
    cx = L * np.cos(ang)
    cy = L * (np.cos(ang) - np.cos(ang) ** 2) / np.sin(ang)
    cz = np.sqrt(max(L ** 2 - cx ** 2 - cy ** 2, 0.0))
    c = np.array([cx, cy, cz])
    la, lb, lc, al, be, ga = _box_from_vectors(np.array([a, b, c]))
    assert la == pytest.approx(L) and lb == pytest.approx(L) and lc == pytest.approx(L)
    for angle in (al, be, ga):
        assert angle == pytest.approx(109.4712206, abs=1e-3)


def test_box_not_hardcoded_to_90():
    # a genuinely triclinic box must not come back as all-90 (the old orthorhombic-only bug)
    bv = np.array([[30.0, 0.0, 0.0], [5.0, 30.0, 0.0], [4.0, 3.0, 30.0]])
    _, _, _, al, be, ga = _box_from_vectors(bv)
    assert not (al == 90.0 and be == 90.0 and ga == 90.0)


def test_input_box_from_amber_like():
    class FakeInpcrd:
        boxVectors = [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]]
    assert input_box(FakeInpcrd()) == [[3.0, 0, 0], [0, 3.0, 0], [0, 0, 3.0]]


def test_input_box_from_pdb_like():
    class FakeTopo:
        def getPeriodicBoxVectors(self):
            return "BOX"

    class FakePDB:
        boxVectors = None
        topology = FakeTopo()
    assert input_box(FakePDB()) == "BOX"


def test_input_box_none_when_absent():
    class NoBox:
        boxVectors = None
    assert input_box(NoBox()) is None


def test_ml_region_water_atoms_selects_whole_residues():
    """Freeing only part of a water would leave a half-rigid molecule, so membership is per-residue:
    one ML atom anywhere in a water pulls in all of its atoms."""
    from fescout.engines.openmm_nnpmm import OpenMMEngine
    from fescout.cv import CollectiveVariable, CVSet

    class _A:
        def __init__(self, i): self.index = i
    class _R:
        def __init__(self, name, idx): self.name = name; self._idx = idx
        def atoms(self): return [_A(i) for i in self._idx]
    class _T:
        def __init__(self, res): self._res = res
        def residues(self): return self._res

    topo = _T([_R("GPP", [0, 1, 2]), _R("HOH", [3, 4, 5, 6]), _R("HOH", [7, 8, 9, 10])])
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    # ml_region names atom 4 (one H of the first water) -> the whole water is freed, the second is not
    eng = OpenMMEngine(cvset, "unused.parm7", [0, 1, 2, 4], engine_kw={"mlip": "uma"})
    assert eng._ml_region_water_atoms(topo) == {3, 4, 5, 6}
    # a pure-MM run has no ML-region semantics: constraints there are legitimate
    eng_mm = OpenMMEngine(cvset, "unused.parm7", [0, 1, 2, 4], engine_kw={"mlip": "mm"})
    assert eng_mm._ml_region_water_atoms(topo) == set()


def test_engine_state_round_trips_through_a_file(tmp_path):
    """Array tasks share one chained initialization by reading the seed state their window needs."""
    pytest.importorskip("openmm")
    from fescout.engines.openmm_nnpmm import OpenMMEngine
    pos = np.random.default_rng(0).normal(size=(17, 3))
    box = np.diag([3.1, 3.2, 3.3])
    p = tmp_path / "state_0003.npz"
    OpenMMEngine.save_state_to((pos, box), p)
    got_pos, got_box = OpenMMEngine.load_state_from(p)
    np.testing.assert_allclose(got_pos, pos)
    np.testing.assert_allclose(got_box, box)
    with pytest.raises(FileNotFoundError, match="no seed state"):
        OpenMMEngine.load_state_from(tmp_path / "missing.npz")
