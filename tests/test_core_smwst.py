"""End-to-end SMwST on a toy curved-channel surface (no MD engine needed).

The minimum free-energy path of `curved_channel` follows z1 = curve*(z0^2 - 1). A straight initial
string (z1 = 0) must bend onto it; we assert the middle image moves toward the channel and the string
stays connected and ordered."""
import numpy as np

from fescout.cv import CollectiveVariable, CVSet
from fescout.engines.mock import MockEngine, curved_channel
from fescout.string import String
from fescout.smwst import SMwSTRunner


import pytest


def _cvset():
    return CVSet([CollectiveVariable("distance", [(0, 1)], name="cv0"),
                  CollectiveVariable("distance", [(2, 3)], name="cv1")])


def test_initialize_wraps_divergence_with_clear_error(monkeypatch):
    """A diverging equilibration (NaN) is re-raised as a clear, actionable error naming the image."""
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    engine = MockEngine(cvset, z0=np.array([-1.0]))
    string = String(np.linspace(-1.0, 1.0, 4).reshape(-1, 1))
    runner = SMwSTRunner(engine, cvset, string, k=10.0, swarm_kw={"equil_steps": 5})

    def boom(steps):
        raise RuntimeError("Particle coordinate is NaN")
    monkeypatch.setattr(engine, "run", boom)
    with pytest.raises(RuntimeError, match="diverged during the chained"):
        runner.initialize(np.array([-1.0]))


def test_string_bends_onto_curved_channel():
    curve = 0.8
    cvset = _cvset()
    engine = MockEngine(cvset, potential=curved_channel(barrier=6.0, k_perp=8.0, curve=curve),
                        z0=np.array([-1.0, 0.0]))
    string = String.linear(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 11)

    runner = SMwSTRunner(
        engine, cvset, string, k=40.0,
        swarm_kw={"n_swarm": 60, "swarm_steps": 4, "equil_steps": 150},
        smwst_kw={"n_iterations": 80, "converge_rms_cv": 0.01, "converge_patience": 5, "seed": 1},
        logger=lambda *_: None,
    )
    res = runner.run(init_positions=np.array([-1.0, 0.0]))

    imgs = res.string.images
    # endpoints stay fixed
    np.testing.assert_allclose(imgs[0], [-1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(imgs[-1], [1.0, 0.0], atol=1e-6)
    # z0 advances along the string. Strict monotonicity is not guaranteed with finite images on a
    # curved path (the endpoint-adjacent image can overshoot the product well by a few %); allow a small
    # bounded backtrack but require overall forward progress.
    assert np.all(np.diff(imgs[:, 0]) > -0.12)
    assert imgs[:, 0].max() < 1.12 and imgs[:, 0].min() > -1.12  # overshoot stays bounded near endpoints
    # middle image bent toward the channel min z1 = curve*(0-1) = -curve
    mid = imgs[np.argmin(np.abs(imgs[:, 0]))]
    assert mid[1] < -0.3, f"middle image did not bend: {mid}"
    # the whole string converged onto the analytic MFEP z1 = curve*(z0^2 - 1). A finite smoothing
    # (a=0.1) biases slightly toward a straight line, so we allow a modest deviation rather than 0.
    analytic = curve * (imgs[:, 0] ** 2 - 1.0)
    dev_rms = float(np.sqrt(np.mean((imgs[1:-1, 1] - analytic[1:-1]) ** 2)))
    assert dev_rms < 0.25, f"string not on the MFEP, dev_rms={dev_rms:.3f}"


def test_endpoints_fixed_and_arc_finite():
    cvset = _cvset()
    engine = MockEngine(cvset, z0=np.array([-1.0, 0.0]))
    string = String.linear(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 9)
    runner = SMwSTRunner(engine, cvset, string, k=30.0,
                         swarm_kw={"n_swarm": 20, "swarm_steps": 3, "equil_steps": 50},
                         smwst_kw={"n_iterations": 10, "seed": 2}, logger=lambda *_: None)
    res = runner.run(init_positions=np.array([-1.0, 0.0]))
    assert np.isfinite(res.string.arc_length())
    assert res.string.arc_length() > 0
