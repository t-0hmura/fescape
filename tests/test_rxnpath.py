"""Fixed reaction-coordinate path builder (uses swarmfes.String — skipped where swarmfes is absent)."""
import numpy as np
import pytest

pytest.importorskip("swarmfes")

from fescout.rxnpath import build_fixed_string

INF2 = np.array([np.inf, np.inf])


def test_single_segment_concerted():
    rp = {"segments": [{"from_cv": [0.0, 0.0], "to_cv": [1.0, 2.0], "n_windows": 5}]}
    string, bounds = build_fixed_string(rp, periods=INF2)
    assert string.images.shape == (5, 2)
    assert np.allclose(string.images[0], [0, 0]) and np.allclose(string.images[-1], [1, 2])
    assert bounds == [5]


def test_multi_segment_drops_shared_intermediate():
    rp = {"segments": [{"from_cv": [0, 0], "to_cv": [1, 1], "n_windows": 4},
                       {"from_cv": [1, 1], "to_cv": [2, 0], "n_windows": 4}]}
    string, bounds = build_fixed_string(rp, periods=INF2)
    assert string.images.shape == (7, 2)            # 4 + (4-1), shared midpoint once
    assert bounds == [4, 7]
    assert np.allclose(string.images[3], [1, 1])    # the intermediate appears exactly once


def test_rejects_discontinuous_segments():
    # segment 2 must start where segment 1 ended; otherwise dropping the shared point would silently
    # delete a real waypoint, so the builder rejects it.
    rp = {"segments": [{"from_cv": [0, 0], "to_cv": [1, 1], "n_windows": 4},
                       {"from_cv": [2, 2], "to_cv": [3, 0], "n_windows": 4}]}   # 1,1 != 2,2
    with pytest.raises(ValueError):
        build_fixed_string(rp, periods=INF2)


def test_fallback_to_endpoint_cvs():
    string, bounds = build_fixed_string({}, periods=np.array([np.inf]),
                                        z_react=np.array([0.0]), z_prod=np.array([3.0]))
    assert string.images.shape[0] >= 2
    assert bounds == [string.images.shape[0]]


def test_requires_segments_or_endpoints():
    with pytest.raises(ValueError):
        build_fixed_string({}, periods=np.array([np.inf]))


def test_rejects_short_segment():
    with pytest.raises(ValueError):
        build_fixed_string({"segments": [{"from_cv": [0], "to_cv": [1], "n_windows": 1}]},
                           periods=np.array([np.inf]))


def test_build_fixed_string_periodic_shortest_path():
    # a torsion segment from +3.0 to -3.0 rad must cross the +-pi seam (short, +0.28 rad), NOT sweep
    # the long way through 0; with the bug, the middle window would land near 0.
    rp = {"segments": [{"from_cv": [3.0], "to_cv": [-3.0], "n_windows": 5}]}
    string, _ = build_fixed_string(rp, periods=np.array([2 * np.pi]))
    centers = string.images[:, 0]
    assert np.all(np.abs(centers) > 2.5), centers          # all near +-pi, none near 0


def test_initial_string_from_structures(monkeypatch):
    from swarmfes.cv import CollectiveVariable, CVSet
    import fescout.rxnpath as rx
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="d")])
    # 3 structures with CV (the 0-1 distance) = 1.0, 2.0, 3.0
    coords = {"R": np.array([[0, 0, 0], [1.0, 0, 0]]),
              "I": np.array([[0, 0, 0], [2.0, 0, 0]]),
              "P": np.array([[0, 0, 0], [3.0, 0, 0]])}
    monkeypatch.setattr("swarmfes.config.read_positions_ang", lambda path, top: coords[path])
    string = rx.initial_string_from_structures(["R", "I", "P"], cvset, "top.prmtop", n_images=5)
    assert string.images.shape == (5, 1)
    assert np.isclose(string.images[0, 0], 1.0) and np.isclose(string.images[-1, 0], 3.0)
    assert np.all(np.diff(string.images[:, 0]) > 0)              # monotone through the anchors
    assert np.isclose(string.images[2, 0], 2.0)                 # midpoint hits the intermediate
