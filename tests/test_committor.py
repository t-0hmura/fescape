"""Committor basin logic (pure) + shooting on the MockEngine (needs swarmfes)."""
import numpy as np
import pytest

from fescout.committor import in_basin


def test_in_basin_single_condition():
    names = ["phi", "psi"]
    assert in_basin(np.array([-1.5, 0.0]), {"cv": "phi", "op": "<", "val": -1.0}, names)
    assert not in_basin(np.array([0.0, 0.0]), {"cv": "phi", "op": "<", "val": -1.0}, names)


def test_in_basin_and_of_conditions():
    names = ["phi", "psi"]
    b = [{"cv": "phi", "op": ">", "val": 0.5}, {"cv": "psi", "op": "<", "val": 0.0}]
    assert in_basin(np.array([1.0, -1.0]), b, names)
    assert not in_basin(np.array([1.0, 1.0]), b, names)        # psi fails


def test_in_basin_by_index():
    assert in_basin(np.array([2.0]), {"cv": 0, "op": ">", "val": 1.0}, ["x"])


def test_in_basin_bad_op_raises():
    with pytest.raises(ValueError):
        in_basin(np.array([0.0]), {"cv": 0, "op": "~", "val": 0.0}, ["x"])


def test_shoot_committor_rejects_nonpositive_check_every():
    # validated before any engine use, so no swarmfes needed
    from fescout.committor import shoot_committor
    with pytest.raises(ValueError):
        shoot_committor(None, None, None, {}, {}, n_shots=1, max_steps=10, check_every=0,
                        logger=lambda *_: None)


def test_shoot_committor_rejects_overlapping_basins():
    pytest.importorskip("swarmfes")
    from swarmfes.cv import CollectiveVariable, CVSet
    from swarmfes.engines.mock import MockEngine, double_well
    from fescout.committor import shoot_committor
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(4.0), z0=np.array([0.0]), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": 0.5}     # overlap with bP on (-0.5, 0.5)
    bP = {"cv": "x", "op": ">", "val": -0.5}
    with pytest.raises(ValueError):
        shoot_committor(eng, cvset, np.array([0.0]), bR, bP, n_shots=2, max_steps=50, check_every=5,
                        logger=lambda *_: None)


def test_shoot_commits_to_starting_basin():
    pytest.importorskip("swarmfes")
    from swarmfes.cv import CollectiveVariable, CVSet
    from swarmfes.engines.mock import MockEngine, double_well
    from fescout.committor import shoot_committor
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(5.0), z0=np.array([1.0]), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": -0.8}
    bP = {"cv": "x", "op": ">", "val": 0.8}
    res = shoot_committor(eng, cvset, np.array([1.0]), bR, bP, n_shots=8, max_steps=50,
                          check_every=5, logger=lambda *_: None)
    assert res["pB"] > 0.8 and res["n_P"] >= 6                 # starts in P well -> commits to P


def test_committor_balanced_at_symmetric_barrier():
    pytest.importorskip("swarmfes")
    from swarmfes.cv import CollectiveVariable, CVSet
    from swarmfes.engines.mock import MockEngine, double_well
    from fescout.committor import shoot_committor
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(4.0), z0=np.array([0.0]), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": -0.8}
    bP = {"cv": "x", "op": ">", "val": 0.8}
    res = shoot_committor(eng, cvset, np.array([0.0]), bR, bP, n_shots=40, max_steps=600,
                          check_every=10, logger=lambda *_: None)
    assert res["n_uncommitted"] == 0                          # all commit within max_steps
    assert 0.25 < res["pB"] < 0.75                            # symmetric barrier -> pB ~ 0.5


def test_committor_distribution_spans_basins():
    pytest.importorskip("swarmfes")
    from swarmfes.cv import CollectiveVariable, CVSet
    from swarmfes.engines.mock import MockEngine, double_well
    from fescout.committor import committor_distribution
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    eng = MockEngine(cvset, potential=double_well(4.0), dt=5e-3)
    bR = {"cv": "x", "op": "<", "val": -0.8}
    bP = {"cv": "x", "op": ">", "val": 0.8}
    points = [np.array([-1.0]), np.array([0.0]), np.array([1.0])]   # R well, barrier, P well
    res = committor_distribution(eng, cvset, points, bR, bP, n_shots=8, max_steps=500,
                                 check_every=10, logger=lambda *_: None)
    assert res["n_points"] == 3 and len(res["pB_distribution"]) == 3
    assert res["pB_distribution"][0] < 0.3                    # deep R -> pB ~ 0
    assert res["pB_distribution"][2] > 0.7                    # deep P -> pB ~ 1
    assert np.isfinite(res["pB_mean"])
