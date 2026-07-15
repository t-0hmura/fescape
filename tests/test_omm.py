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
