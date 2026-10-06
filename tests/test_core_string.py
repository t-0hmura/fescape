import numpy as np
import pytest

from fescape.string import String


def test_linear_endpoints_and_spacing():
    z0 = np.array([-1.0, 0.0])
    z1 = np.array([1.0, 0.0])
    s = String.linear(z0, z1, 11)
    np.testing.assert_allclose(s.images[0], z0)
    np.testing.assert_allclose(s.images[-1], z1)
    seg = s.segment_lengths()
    np.testing.assert_allclose(seg, seg[0], rtol=1e-9)  # equal spacing


def test_reparametrize_restores_equal_arc():
    s = String.linear(np.array([0.0]), np.array([10.0]), 11)
    # bunch the interior images up
    s.images[1:-1, 0] = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 5.0, 6.0, 8.0, 9.0])
    s.reparametrize()
    seg = s.segment_lengths()
    np.testing.assert_allclose(seg, seg.mean(), rtol=1e-6)
    assert s.images[0, 0] == pytest.approx(0.0)
    assert s.images[-1, 0] == pytest.approx(10.0)


def test_smooth_keeps_endpoints():
    s = String.linear(np.array([-1.0]), np.array([1.0]), 9)
    s.images[4, 0] += 0.5  # a kink
    e0, e1 = s.images[0].copy(), s.images[-1].copy()
    s.smooth(0.2)
    np.testing.assert_allclose(s.images[0], e0)
    np.testing.assert_allclose(s.images[-1], e1)


def test_periodic_arc_uses_shortest_path():
    per = np.array([2 * np.pi])
    # from 170 deg to -170 deg: shortest path is 20 deg, not 340
    z0 = np.array([np.deg2rad(170)])
    z1 = np.array([np.deg2rad(-170)])
    s = String.linear(z0, z1, 5, periods=per)
    assert s.arc_length() == pytest.approx(np.deg2rad(20), abs=1e-6)


def test_update_fix_endpoints():
    s = String.linear(np.array([0.0]), np.array([1.0]), 5)
    drift = np.full((5, 1), 0.3)
    e0, e1 = s.images[0].copy(), s.images[-1].copy()
    s.update(drift, fix_endpoints=True)
    np.testing.assert_allclose(s.images[0], e0)
    np.testing.assert_allclose(s.images[-1], e1)
    assert s.images[2, 0] == pytest.approx(0.5 + 0.3)


def test_perpendicular_drift_zero_when_parallel():
    s = String.linear(np.array([0.0, 0.0]), np.array([1.0, 0.0]), 5)
    # drift purely along the path tangent (x) -> perpendicular component ~ 0
    drift = np.tile(np.array([0.2, 0.0]), (5, 1))
    perp = s.perpendicular_drift(drift)
    assert np.linalg.norm(perp) == pytest.approx(0.0, abs=1e-9)
