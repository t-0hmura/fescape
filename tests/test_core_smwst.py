"""End-to-end SMwST on a toy curved-channel surface (no MD engine needed).

The minimum free-energy path of `curved_channel` follows z1 = curve*(z0^2 - 1). A straight initial
string (z1 = 0) must bend onto it; we assert the middle image moves toward the channel and the string
stays connected and ordered."""
import numpy as np

from fescout.cv import CollectiveVariable, CVSet
from fescout.engines.mock import MockEngine, curved_channel, double_well
from fescout.string import String
from fescout.smwst import SMwSTRunner


import pytest


def _cvset():
    return CVSet([CollectiveVariable("distance", [(0, 1)], name="cv0"),
                  CollectiveVariable("distance", [(2, 3)], name="cv1")])


def test_initialize_wraps_divergence_with_clear_error(monkeypatch):
    """A diverging equilibration (NaN) is re-raised as a clear, actionable error naming the image."""
    cvset = _cvset()
    engine = MockEngine(cvset, z0=np.array([-1.0, 0.0]))
    string = String.linear(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 4)
    runner = SMwSTRunner(engine, cvset, string, k=10.0, swarm_kw={"equil_steps": 5})

    def boom(steps):
        raise RuntimeError("Particle coordinate is NaN")
    monkeypatch.setattr(engine, "run", boom)
    with pytest.raises(RuntimeError, match="diverged during the chained"):
        runner.initialize(np.array([-1.0, 0.0]))


def test_initialize_applies_configured_minimize_steps_to_every_image(monkeypatch):
    cvset = _cvset()
    engine = MockEngine(cvset, z0=np.array([-1.0, 0.0]))
    string = String.linear(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 4)
    runner = SMwSTRunner(
        engine, cvset, string, k=10.0,
        swarm_kw={"equil_steps": 0, "minimize_steps": 1234, "initialize_method": "minimize"},
    )
    calls = []
    monkeypatch.setattr(engine, "minimize", lambda steps=0: calls.append(steps))

    runner.initialize(np.array([-1.0, 0.0]))

    assert calls == [1234] * (string.n_images + 1)


def test_steered_initialization_minimizes_only_the_start(monkeypatch):
    cvset = _cvset()
    engine = MockEngine(cvset, z0=np.array([-1.0, 0.0]))
    string = String.linear(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 4)
    runner = SMwSTRunner(
        engine, cvset, string, k=20.0,
        swarm_kw={"equil_steps": 0, "minimize_steps": 1234, "initialize_method": "steered_md",
                  "steer_steps": 20, "steer_stages": 4},
    )
    calls = []
    monkeypatch.setattr(engine, "minimize", lambda steps=0: calls.append(steps))

    runner.initialize(np.array([-1.0, 0.0]))

    assert calls == [1234]
    assert runner.image_cvs.shape == string.images.shape


def test_seed_placement_gate_detects_a_basin_collapsed_barrier_image(tmp_path):
    from fescout.stages.umbrella import _validate_seed_placement

    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    centers = np.linspace(-1.0, 1.0, 5).reshape(-1, 1)
    # The nominal barrier image at 0 duplicated the reactant-side neighbor at -0.5.
    achieved = centers.copy()
    achieved[2, 0] = -0.5

    diag = _validate_seed_placement(
        cvset, centers, achieved, 0.5, tmp_path, logger=lambda *_: None)

    assert diag["accepted"].tolist() == [True, True, False, True, True]
    assert diag["error_norm"][2] == pytest.approx(0.5)
    assert diag["max_error"][2] == pytest.approx(0.25)
    with np.load(tmp_path / "seed_diagnostics.npz") as saved:
        assert not bool(saved["accepted"][2])


def test_steered_initialization_improves_double_well_barrier_seed():
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    string = String(np.linspace(-1.0, 1.0, 9).reshape(-1, 1))

    legacy_engine = MockEngine(
        cvset, potential=double_well(barrier=6.0), D=0.0, z0=np.array([-1.0]))
    legacy = SMwSTRunner(
        legacy_engine, cvset, string.copy(), k=20.0,
        swarm_kw={"equil_steps": 0, "minimize_steps": 2000, "initialize_method": "minimize"},
        logger=lambda *_: None,
    )
    legacy.initialize(np.array([-1.0]))

    steered_engine = MockEngine(
        cvset, potential=double_well(barrier=6.0), D=0.2, dt=1e-3, z0=np.array([-1.0]))
    steered = SMwSTRunner(
        steered_engine, cvset, string.copy(), k=80.0,
        swarm_kw={"equil_steps": 500, "minimize_steps": 2000, "initialize_method": "steered_md",
                  "steer_steps": 1000, "steer_stages": 20},
        smwst_kw={"seed": 7}, logger=lambda *_: None,
    )
    steered.initialize(np.array([-1.0]))

    mid = string.n_images // 2
    legacy_error = abs(float(legacy.image_cvs[mid, 0] - string.images[mid, 0]))
    steered_error = abs(float(steered.image_cvs[mid, 0] - string.images[mid, 0]))
    assert legacy_error > 0.25
    assert steered_error < 0.125


def test_single_cv_string_optimization_is_rejected():
    """A 1-CV string is a no-op, not an optimization: the perpendicular drift is identically zero, so the
    run would report convergence without ever moving. run() must refuse before any sampling happens."""
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    engine = MockEngine(cvset, z0=np.array([-1.0]))
    string = String(np.linspace(-1.0, 1.0, 4).reshape(-1, 1))
    runner = SMwSTRunner(engine, cvset, string, k=10.0, swarm_kw={"equil_steps": 5},
                         logger=lambda *_: None)
    with pytest.raises(ValueError, match="at least 2 collective variables"):
        runner.run(init_positions=np.array([-1.0]))


def test_perpendicular_drift_is_zero_in_one_dimension():
    """The mechanism behind the guard above, asserted directly: in a 1-D CV space every drift is tangential."""
    string = String(np.linspace(-1.0, 1.0, 5).reshape(-1, 1))
    drifts = np.array([[0.31], [-0.42], [0.77], [-0.05], [0.19]])
    np.testing.assert_allclose(string.perpendicular_drift(drifts), 0.0, atol=1e-12)
    # ... whereas with 2 CVs a drift off the path direction survives the projection.
    s2 = String(np.column_stack([np.linspace(-1.0, 1.0, 5), np.zeros(5)]))
    perp2 = s2.perpendicular_drift(np.tile(np.array([0.0, 0.5]), (5, 1)))
    assert np.abs(perp2).max() > 0.4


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


def test_one_cv_runner_still_initializes_for_umbrella():
    """`fescout umbrella` builds an SMwSTRunner purely to seed its windows by chained restrained
    equilibration and never iterates, so a single-CV umbrella must keep working. Only run() is refused."""
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    engine = MockEngine(cvset, z0=np.array([-1.0]))
    string = String(np.linspace(-1.0, 1.0, 4).reshape(-1, 1))
    runner = SMwSTRunner(engine, cvset, string, k=10.0, swarm_kw={"equil_steps": 5},
                         logger=lambda *_: None)
    runner.initialize(np.array([-1.0]))                 # must NOT raise
    assert len(runner.image_states) == 4
    with pytest.raises(ValueError, match="at least 2 collective variables"):
        runner.run()


def test_zero_iterations_is_refused():
    """n_iterations=0 would sample the initial interpolation and report it as an optimized path."""
    cvset = _cvset()
    engine = MockEngine(cvset, z0=np.array([-1.0, 0.0]))
    string = String.linear(np.array([-1.0, 0.0]), np.array([1.0, 0.0]), 4)
    runner = SMwSTRunner(engine, cvset, string, k=10.0, smwst_kw={"n_iterations": 0},
                         logger=lambda *_: None)
    with pytest.raises(ValueError, match="n_iterations must be >= 1"):
        runner.run(init_positions=np.array([-1.0, 0.0]))


def test_all_rejected_swarm_cannot_establish_convergence(monkeypatch):
    from fescout.swarm import SwarmResult
    cvset = _cvset()
    engine = MockEngine(cvset, z0=np.array([-1., 0.]))
    string = String.linear(np.array([-1., 0.]), np.array([1., 0.]), 4)
    runner = SMwSTRunner(engine, cvset, string, k=10.)
    runner.image_states = [None]*4
    rejected = SwarmResult(np.zeros(2), np.empty((0,2)), np.empty((0,2)), None, 0, 20)
    monkeypatch.setattr('fescout.smwst.run_swarm', lambda *a, **k: rejected)
    with pytest.raises(RuntimeError, match='no usable swarm trajectories'):
        runner.iterate_once(0)
