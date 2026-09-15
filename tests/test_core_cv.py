import numpy as np
import pytest

from fescout.cv import CollectiveVariable, CVSet


def test_distance():
    cv = CollectiveVariable("distance", [(0, 1)])
    pos = np.array([[0.0, 0, 0], [3.0, 4.0, 0]])
    assert cv.value(pos) == pytest.approx(5.0)


def test_distance_vectorized():
    cv = CollectiveVariable("distance", [(0, 1)])
    frames = np.array([[[0, 0, 0], [1.0, 0, 0]], [[0, 0, 0], [2.0, 0, 0]]])
    np.testing.assert_allclose(cv.value(frames), [1.0, 2.0])


def test_distance_difference():
    cv = CollectiveVariable("distance_difference", [(0, 1), (2, 3)])
    pos = np.array([[0, 0, 0], [2.0, 0, 0], [0, 0, 0], [5.0, 0, 0]])
    assert cv.value(pos) == pytest.approx(2.0 - 5.0)


def test_torsion_90deg():
    # i,j,k,l forming a +90 degree dihedral
    pos = np.array([[0, 1.0, 0], [0, 0, 0], [1.0, 0, 0], [1.0, 0, 1.0]])
    cv = CollectiveVariable("torsion", [(0, 1, 2, 3)])
    assert cv.value(pos) == pytest.approx(np.pi / 2, abs=1e-6)
    assert cv.unit == "rad"
    assert cv.period == pytest.approx(2 * np.pi)


def test_coordination_monotonic():
    # one short contact contributes ~1, one long contact ~0
    cv = CollectiveVariable("coordination", [(0, 1), (0, 2)], r0=2.0)
    pos = np.array([[0, 0, 0], [1.0, 0, 0], [10.0, 0, 0]])
    val = cv.value(pos)
    assert 0.9 < val < 2.0


def test_cvset_periodic_diff():
    cv = CollectiveVariable("torsion", [(0, 1, 2, 3)])
    s = CVSet([cv])
    # 179 deg and -179 deg are 2 deg apart, not 358
    a = np.array([np.deg2rad(179)])
    b = np.array([np.deg2rad(-179)])
    d = s.diff(a, b)[0]
    assert abs(d) == pytest.approx(np.deg2rad(2), abs=1e-6)
    assert s.distance(a, b) == pytest.approx(np.deg2rad(2), abs=1e-6)


def test_cvset_value_shape():
    s = CVSet([CollectiveVariable("distance", [(0, 1)]),
               CollectiveVariable("distance", [(1, 2)])])
    pos = np.array([[0, 0, 0], [1.0, 0, 0], [1.0, 2.0, 0]])
    v = s.value(pos)
    assert v.shape == (2,)
    np.testing.assert_allclose(v, [1.0, 2.0])


@pytest.mark.parametrize("box", [np.diag([10.0, 12.0, 14.0]),
                                 np.array([[10.0, 0, 0], [4.0, 8.0, 0], [2.0, 1.0, 9.0]])])
def test_all_cv_kinds_are_invariant_to_independent_atom_images(box):
    positions = np.array([[0.2, 1.2, 0.2], [0.2, 0.2, 0.2],
                          [1.2, 0.2, 0.2], [1.2, 0.2, 1.2]])
    cvs = CVSet([CollectiveVariable("distance", [(0, 1)]),
                 CollectiveVariable("distance_difference", [(0, 1), (1, 3)]),
                 CollectiveVariable("torsion", [(0, 1, 2, 3)]),
                 CollectiveVariable("coordination", [(0, 1), (1, 3)], r0=1.0)])
    shifted = positions + np.array([[1, -2, 1], [0, 1, 2], [-1, 0, 1], [2, 2, -1]]) @ box
    expected = cvs.value(positions)
    assert expected[2] == pytest.approx(np.pi / 2)
    np.testing.assert_allclose(cvs.value(shifted, box), expected, atol=1e-12)
    np.testing.assert_allclose(cvs.value(np.array([positions, shifted]), box),
                               np.array([expected, expected]), atol=1e-12)


def test_distance_uses_live_box_for_each_frame():
    cvs = CVSet([CollectiveVariable("distance", [(0, 1)])])
    positions = np.array([[[0, 0, 0], [9, 0, 0]], [[0, 0, 0], [9, 0, 0]]], dtype=float)
    boxes = np.array([np.eye(3) * 10, np.eye(3) * 12])
    np.testing.assert_allclose(cvs.value(positions, boxes), [[1], [3]])
    np.testing.assert_allclose(cvs.value(positions), [[9], [9]])


def test_spatial_pbc_does_not_wrap_distance_cv_space():
    cvs = CVSet([CollectiveVariable("distance", [(0, 1)]),
                 CollectiveVariable("torsion", [(0, 1, 2, 3)])])
    delta = cvs.diff(np.array([9.0, np.deg2rad(179)]), np.array([1.0, np.deg2rad(-179)]))
    np.testing.assert_allclose(delta, [8.0, np.deg2rad(-2)], atol=1e-12)
