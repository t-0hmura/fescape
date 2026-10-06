"""select_platform must fall back on a FIRST-EXECUTION kernel error, not only a Context-creation error.

This is the test that would have caught the portability bug: on an old-driver GPU the OpenMM CUDA kernel
loads lazily at the first force eval, so CUDA_ERROR_UNSUPPORTED_PTX_VERSION fires at the probe / minimize /
step — after a creation-only loop already committed to CUDA. GPU-free: it stubs fescape._omm._omm().
"""
import pytest

import fescape._omm as omm


class _FakeState:
    pass


class _FakeCtx:
    """Context whose getState (the probe) raises a PTX error on the platform(s) in ``failing``."""
    def __init__(self, platform, failing):
        self.platform = platform
        self._failing = failing
        self.positions = None

    def setPositions(self, pos):
        self.positions = pos

    def setPeriodicBoxVectors(self, *box):
        self.box = box

    def computeVirtualSites(self):
        pass

    def getState(self, **kw):
        if self.platform in self._failing:
            raise RuntimeError("Error loading CUDA module: CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)")
        return _FakeState()


def _fake_mm(failing):
    class FakeMM:
        class Platform:
            @staticmethod
            def getPlatformByName(name):
                return name          # the name string doubles as the platform handle
        @staticmethod
        def Context(system, integ, plat, props):
            return _FakeCtx(plat, failing)
    return FakeMM


def test_falls_back_when_probe_raises_on_first_platform(monkeypatch):
    # CUDA's probe raises the PTX error (as it would at first kernel exec on an old driver) -> pick OpenCL.
    monkeypatch.setattr(omm, "_omm", lambda: (_fake_mm({"CUDA"}), None, None))
    ctx, integ, name = omm.select_platform(
        object(), (lambda: object()), candidates=["CUDA", "OpenCL", "CPU"],
        precision="double", positions=[[0.0, 0.0, 0.0]])
    assert name == "OpenCL"
    assert ctx.positions is not None      # probe ran on the real geometry, not default zeros


def test_falls_all_the_way_to_cpu(monkeypatch):
    monkeypatch.setattr(omm, "_omm", lambda: (_fake_mm({"CUDA", "OpenCL"}), None, None))
    _, _, name = omm.select_platform(
        object(), (lambda: object()), candidates=["CUDA", "OpenCL", "CPU"],
        precision="double", positions=[[0.0, 0.0, 0.0]])
    assert name == "CPU"


def test_raises_when_every_platform_fails(monkeypatch):
    monkeypatch.setattr(omm, "_omm", lambda: (_fake_mm({"CUDA", "OpenCL", "CPU"}), None, None))
    with pytest.raises(RuntimeError, match="no usable OpenMM platform"):
        omm.select_platform(object(), (lambda: object()), candidates=["CUDA", "OpenCL", "CPU"],
                            precision="double", positions=[[0.0, 0.0, 0.0]])
