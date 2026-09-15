"""Box-vector -> [a,b,c,alpha,beta,gamma] conversion and input-box extraction.

_box_from_vectors is pure numpy (no OpenMM import), so it runs on the CPU CI runner.
"""
import numpy as np
import pytest

from fescout._omm import _box_from_vectors, _platform_properties, input_box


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


def test_worker_gpu_pins_cuda_and_opencl():
    assert _platform_properties("CUDA", "double", 3) == {
        "CudaPrecision": "double", "CudaDeviceIndex": "0",
    }
    assert _platform_properties("OpenCL", "mixed", 0) == {
        "OpenCLPrecision": "mixed", "OpenCLDeviceIndex": "0",
    }
    assert _platform_properties("CPU", "double", 3) == {}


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


def test_engine_close_drops_runtime_references():
    from fescout.engines.openmm_nnpmm import OpenMMEngine

    eng = OpenMMEngine.__new__(OpenMMEngine)
    eng.context = object()
    eng.integrator = object()
    eng.system = object()
    eng.topology = object()
    eng._system_info = {"system": eng.system}
    eng._built = True
    eng.close()
    assert eng.context is eng.integrator is eng.system is eng.topology is None
    assert eng._system_info == {}
    assert eng._built is False


def test_integrator_seed_must_be_positive_and_set_before_build():
    from fescout.engines.openmm_nnpmm import OpenMMEngine

    eng = OpenMMEngine.__new__(OpenMMEngine)
    eng._built = False
    eng._integrator_seed = None
    eng.set_integrator_seed(20260727)
    assert eng._integrator_seed == 20260727
    with pytest.raises(ValueError, match="positive"):
        eng.set_integrator_seed(0)
    eng._built = True
    with pytest.raises(RuntimeError, match="before build"):
        eng.set_integrator_seed(7)


def test_force_debug_separates_mm_restraint_and_mlmm_groups(tmp_path):
    mm = pytest.importorskip("openmm")
    app = pytest.importorskip("openmm.app")
    from openmm import unit
    from fescout.cv import CollectiveVariable, CVSet
    from fescout.engines.openmm_nnpmm import OpenMMEngine

    top = app.Topology()
    residue = top.addResidue("LIG", top.addChain())
    a0 = top.addAtom("C1", app.element.carbon, residue)
    a1 = top.addAtom("C2", app.element.carbon, residue)
    top.addBond(a0, a1)
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="d")])

    system = mm.System()
    system.addParticle(12.0)
    system.addParticle(12.0)
    for group, scale in ((0, 100.0), (30, 20.0), (31, 5.0)):
        force = mm.HarmonicBondForce()
        force.addBond(0, 1, 0.15, scale)
        force.setForceGroup(group)
        system.addForce(force)
    integrator = mm.VerletIntegrator(1.0 * unit.femtoseconds)
    context = mm.Context(system, integrator, mm.Platform.getPlatformByName("Reference"))
    context.setPositions([[0, 0, 0], [0.17, 0, 0]] * unit.nanometer)

    engine = OpenMMEngine(cvset, "unused.parm7", [0, 1], engine_kw={"mlip": "mm"})
    engine.enable_force_debug(tmp_path, interval=1, top_n=2)
    engine.system, engine.context, engine.integrator, engine.topology = system, context, integrator, top
    engine._old_to_new = np.arange(top.getNumAtoms())
    engine._built = True
    summary = engine._capture_force_diagnostics("fixture")

    assert set(summary["components"]) == {
        "mm_residual", "restraint", "mlmm_correction", "total"}
    assert summary["components"]["total"]["top_forces"][0]["particle"] in (0, 1)
    assert len(summary["components"]["total"]["top_forces"][0]["position_ang"]) == 3
    import json
    rows = [json.loads(line) for line in (tmp_path / "force_diagnostics.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["event"] == "fixture"


def test_force_debug_failure_keeps_one_coherent_oniom_generation(tmp_path):
    from fescout.engines.openmm_nnpmm import OpenMMEngine

    engine = OpenMMEngine.__new__(OpenMMEngine)
    engine._force_debug = {"dir": tmp_path, "label": "coherent", "step": 7}
    engine._last_force_snapshot = {
        "positions_ang": np.ones((2, 3)),
        "oniom_evaluation": np.asarray(11),
        "oniom_model_positions_ang": np.full((1, 3), 11.0),
    }
    # A later callback may finish while the integrator is failing. It must not be merged into the
    # last completed full-system capture.
    engine._oniom_diagnostics = {
        "evaluation": 12,
        "model_positions_ang": np.full((1, 3), 12.0),
        "f_mm_model_kjmol_nm": np.full((1, 3), 2**31, dtype=float),
    }
    engine._dump_force_debug_failure("integrator", RuntimeError("boom"))
    with np.load(tmp_path / "failure_coherent_integrator_step000007.npz") as saved:
        assert int(saved["oniom_evaluation"]) == 11
        np.testing.assert_allclose(saved["oniom_model_positions_ang"], 11.0)
        assert int(saved["failure_oniom_evaluation"]) == 12
        np.testing.assert_allclose(saved["failure_oniom_model_positions_ang"], 12.0)
        np.testing.assert_allclose(saved["failure_oniom_f_mm_model_kjmol_nm"], 2**31)


def test_force_debug_pre_capture_failure_is_dumped():
    from fescout.engines.openmm_nnpmm import OpenMMEngine

    engine = OpenMMEngine.__new__(OpenMMEngine)
    engine._force_debug = {"interval": 1}
    dumped = []

    def fail(_event):
        raise FloatingPointError("bad starting state")

    engine._capture_force_diagnostics = fail
    engine._dump_force_debug_failure = lambda event, exc: dumped.append((event, str(exc)))
    with pytest.raises(FloatingPointError, match="bad starting state"):
        engine.run(1)
    assert dumped == [("integrator", "bad starting state")]
