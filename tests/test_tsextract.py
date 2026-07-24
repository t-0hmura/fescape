"""Barrier-finding logic for TS extraction (pure numpy / scipy — no OpenMM/parmed needed).

Covers the segment-split off-by-one, the reactant-side-basin barrier reference, and the peak-detection
multi-TS path for a freely optimized `string`.
"""
import numpy as np
import pytest

from fescout.tsextract import _segment_barriers, _reactant_side_basin, _peak_barriers, _read_frames


def _grid(n=101):
    return np.linspace(0.0, 1.0, n)


def test_segment_split_is_contiguous_no_gap():
    # M=7 images, bounds=[4,7]: the shared intermediate is image index 3 (s=0.5). Segment 2 must span
    # [0.5, 1.0]; a barrier at s=0.55 (which the old off-by-one dropped) must be captured.
    s = _grid()
    F = 8.0 * np.exp(-((s - 0.25) / 0.05) ** 2) + 6.0 * np.exp(-((s - 0.55) / 0.05) ** 2)
    barriers = _segment_barriers(F, s, np.linspace(0, 1, 7), bounds=[4, 7])
    assert len(barriers) == 2
    assert barriers[0]["s_peak"] == pytest.approx(0.25, abs=0.02)
    assert barriers[1]["s_peak"] == pytest.approx(0.55, abs=0.02)   # in the former gap, now captured


def test_reactant_side_basin_reference():
    # reactant basin (s<=peak) = 5, peak = 10, product basin = 0. The forward barrier is 10-5=5,
    # NOT 10-0 (the lower product basin).
    s = _grid()
    F = np.interp(s, [0.0, 0.5, 1.0], [5.0, 10.0, 0.0])
    region = np.ones_like(s, dtype=bool)
    basin = _reactant_side_basin(F, s, region, s_peak=0.5)
    assert basin == pytest.approx(5.0, abs=1e-6)
    bar = _segment_barriers(F, s, np.array([0.0, 1.0]), bounds=[2])   # single segment, whole path
    assert bar[0]["barrier_kcal"] == pytest.approx(5.0, abs=0.05)


def test_peak_barriers_single_and_double():
    pytest.importorskip("scipy")
    s = _grid()
    one = _peak_barriers(3.0 * np.exp(-((s - 0.5) / 0.08) ** 2), s)
    assert len(one) == 1 and one[0]["s_peak"] == pytest.approx(0.5, abs=0.02)

    two = _peak_barriers(8.0 * np.exp(-((s - 0.3) / 0.05) ** 2)
                         + 6.0 * np.exp(-((s - 0.7) / 0.05) ** 2), s)
    assert len(two) == 2
    assert two[0]["s_peak"] == pytest.approx(0.3, abs=0.02)
    assert two[1]["s_peak"] == pytest.approx(0.7, abs=0.02)


def test_read_frames_reads_only_requested(tmp_path):
    pytest.importorskip("scipy")
    from scipy.io import netcdf_file
    nc = tmp_path / "t.nc"
    nframes, natoms = 5, 3
    coords = np.arange(nframes * natoms * 3, dtype="float32").reshape(nframes, natoms, 3)
    cl = np.arange(nframes * 3, dtype="float32").reshape(nframes, 3) + 10.0
    f = netcdf_file(str(nc), "w")
    f.createDimension("frame", None); f.createDimension("atom", natoms); f.createDimension("spatial", 3)
    f.createVariable("coordinates", "f", ("frame", "atom", "spatial"))[:] = coords
    f.createVariable("cell_lengths", "f", ("frame", "spatial"))[:] = cl
    f.createVariable("cell_angles", "f", ("frame", "spatial"))[:] = np.full((nframes, 3), 90.0, "float32")
    f.close()
    got, boxes = _read_frames(nc, [0, 3])                 # only frames 0 and 3
    assert got.shape == (2, natoms, 3)
    assert np.allclose(got[0], coords[0]) and np.allclose(got[1], coords[3])
    assert boxes.shape == (2, 6)
    assert np.allclose(boxes[1], [cl[3, 0], cl[3, 1], cl[3, 2], 90.0, 90.0, 90.0])


def test_peak_barriers_monotonic_falls_back_to_global_max():
    pytest.importorskip("scipy")
    s = _grid()
    F = 5.0 * s                                          # monotonic ramp, max at the right boundary
    bars = _peak_barriers(F, s)
    assert len(bars) == 1 and bars[0]["s_peak"] == pytest.approx(1.0, abs=0.02)


def test_peak_barriers_step2_referenced_to_intermediate_not_reactant():
    # R=0, TS1=5, intermediate=2, TS2=8, P=1. The HIGHEST peak (TS2) must be referenced to the
    # intermediate valley (barrier 6), NOT to the reactant (which scipy's topographic left base would
    # give as 8).
    pytest.importorskip("scipy")
    s = _grid()
    F = np.interp(s, [0.0, 0.3, 0.5, 0.7, 1.0], [0.0, 5.0, 2.0, 8.0, 1.0])
    bars = _peak_barriers(F, s)
    assert len(bars) == 2
    assert bars[0]["barrier_kcal"] == pytest.approx(5.0, abs=0.2)   # TS1 - reactant
    assert bars[1]["barrier_kcal"] == pytest.approx(6.0, abs=0.2)   # TS2 - intermediate (NOT - reactant)
