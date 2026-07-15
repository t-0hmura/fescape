"""FES recovery on the toy double well (requires pymbar).

The mock engine samples Boltzmann at kT = 1 (reduced units), so we set the FES temperature to make
kB*T = 1 and check the recovered 1D PMF barrier matches the known double-well barrier height."""
import numpy as np
import pytest

from fescout.cv import CollectiveVariable, CVSet
from fescout.engines.mock import MockEngine, double_well
from fescout.string import String
from fescout import fes

pytest.importorskip("pymbar")

KT1_TEMP = 1.0 / fes.KB_KCAL  # temperature giving kB*T = 1 reduced unit


def test_umbrella_mbar_recovers_barrier():
    barrier = 5.0
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    engine = MockEngine(cvset, potential=double_well(barrier=barrier), dt=5e-3,
                        z0=np.array([-1.0]))
    # umbrella windows spanning both wells and the barrier
    centers = np.linspace(-1.3, 1.3, 15).reshape(-1, 1)
    string = String(centers)
    k = 25.0
    fes_kw = {"temperature_K": KT1_TEMP, "window_steps": 12000,
              "window_equil_steps": 2000, "n_bins_s": 20}
    samples = fes.run_umbrella(engine, cvset, string, k=k, fes_kw=fes_kw, logger=lambda *_: None)
    out = fes.fes_mbar(samples, centers, k, cvset, fes_kw=fes_kw)
    F = out["F_s"]
    barrier_recovered = np.nanmax(F) - np.nanmin(F)
    assert barrier - 1.7 < barrier_recovered < barrier + 1.7, f"barrier={barrier_recovered}"
    # barrier should sit near the middle of the path (s ~ 0.5)
    s_at_max = out["s"][np.nanargmax(F)]
    assert 0.3 < s_at_max < 0.7


def test_1d_pmf_empty_sbins_no_keyerror():
    """Sparse window coverage leaves some path-CV s-bins empty; the 1D PMF must NaN them rather than
    raise pymbar's KeyError (regression: the AVE reaction FES crashed on KeyError at an empty s-bin)."""
    rng = np.random.default_rng(1)
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="x")])
    centers = np.linspace(-1.3, 1.3, 6).reshape(-1, 1)              # only 6 windows
    samples = [c + 0.05 * rng.standard_normal((200, 1)) for c in centers]  # tight -> gaps in s
    out = fes.fes_mbar(samples, centers, 25.0, cvset,
                       fes_kw={"temperature_K": KT1_TEMP, "n_bins_s": 60})  # 60 bins >> 6 windows
    F = out["F_s"]
    assert np.isnan(F).any() and np.isfinite(F).any()              # empty bins NaN, sampled bins finite
    assert np.isfinite(np.nanmax(F) - np.nanmin(F))                # barrier still computable
    assert F.shape == out["s"].shape == out["dF_s"].shape


def test_2d_fes_diagonal_path_no_keyerror():
    """A 2-CV path populates only a diagonal band; the 2D FES must fill empty corner bins with NaN
    instead of raising pymbar's KeyError (regression for the 'returning 1D PMF only' degradation)."""
    rng = np.random.default_rng(0)
    cvset = CVSet([CollectiveVariable("distance", [(0, 1)], name="cv0"),
                   CollectiveVariable("distance", [(2, 3)], name="cv1")])
    centers = np.linspace([-1.3, 1.3], [1.3, -1.3], 8)        # diagonal reaction path
    samples = [c + 0.12 * rng.standard_normal((300, 2)) for c in centers]
    out = fes.fes_mbar(samples, centers, 30.0, cvset,
                       fes_kw={"temperature_K": KT1_TEMP, "n_bins_s": 16})
    assert "F_z" in out, "2D FES (F_z) missing — the histogram path silently fell back to 1D"
    Fz = out["F_z"]
    assert Fz.shape == (40, 40)
    assert np.isnan(Fz).any() and np.isfinite(Fz).any()       # empty corners NaN, populated band finite
    assert np.nanmin(Fz) == pytest.approx(0.0, abs=1e-6)      # from-lowest reference
