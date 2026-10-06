"""Spatial image invariants, with independent lattice-enumeration references."""
from itertools import product

import numpy as np
import pytest

from fescape.geometry import MoleculeGraph, coimage_selection, minimum_image, whole_molecules


CELLS = [np.diag([10.0, 12.0, 14.0]),
         np.array([[10.0, 0, 0], [4.0, 8.0, 0], [2.0, 1.0, 9.0]])]


@pytest.mark.parametrize("box", CELLS)
def test_mic_matches_lattice_enumeration_and_image_shifts(box):
    fractional = np.array([[0.49, 0.49, 0.0], [-0.48, 0.48, 0.4], [0.8, -0.9, 0.7]])
    vectors = fractional @ box
    lattice = np.asarray(list(product(range(-2, 3), repeat=3))) @ box
    candidates = vectors[:, None, :] - lattice
    norms = np.linalg.norm(candidates, axis=-1)
    expected = candidates[np.arange(len(vectors)), np.argmin(norms, axis=1)]
    np.testing.assert_allclose(minimum_image(vectors, box), expected, atol=1e-12)
    shifts = np.array([[3, -2, 1], [-1, 4, -2], [1, 1, -3]]) @ box
    np.testing.assert_allclose(minimum_image(vectors + shifts, box), expected, atol=1e-12)


def test_skew_cell_needs_more_than_fractional_rounding():
    box = CELLS[1]
    vector = np.array([0.49, 0.49, 0.0]) @ box
    assert np.linalg.norm(minimum_image(vector, box)) < np.linalg.norm(vector) - 1.0


def test_mic_frame_specific_boxes_and_no_box():
    vectors = np.array([[9.0, 0, 0], [9.0, 0, 0]])
    boxes = np.array([np.eye(3) * 10, np.eye(3) * 12])
    np.testing.assert_allclose(minimum_image(vectors, boxes), [[-1, 0, 0], [-3, 0, 0]])
    np.testing.assert_array_equal(minimum_image(vectors), vectors)
    assert minimum_image(np.empty((0, 3)), boxes[0]).shape == (0, 3)


@pytest.mark.parametrize("box", [np.zeros((3, 3)), np.full((3, 3), np.nan), np.ones(3)])
def test_invalid_cell_is_not_treated_as_vacuum(box):
    with pytest.raises(ValueError, match="box_ang"):
        minimum_image([1.0, 0, 0], box)


@pytest.mark.parametrize("box", CELLS)
def test_whole_molecules_repairs_individually_wrapped_ring(box):
    positions = np.array([[0.2, 0.1, 0], [1.2, 0.1, 0], [1.2, 1.1, 0], [0.2, 1.1, 0]])
    bonds = [(0, 1), (1, 2), (2, 3), (3, 0)]
    shifts = np.array([[0, 0, 0], [1, -1, 0], [0, 1, -1], [-1, 0, 1]]) @ box
    wrapped = positions + shifts
    original = wrapped.copy()
    graph = MoleculeGraph(len(positions), bonds)
    np.testing.assert_allclose(whole_molecules(wrapped, bonds, box, graph=graph), positions, atol=1e-12)
    np.testing.assert_array_equal(wrapped, original)
    np.testing.assert_allclose(whole_molecules(positions, bonds, box), positions, atol=1e-12)


def test_whole_chain_may_extend_over_more_than_one_cell():
    positions = np.array([[i * 2.0, 0, 0] for i in range(9)])
    bonds = [(i, i + 1) for i in range(8)]
    box = np.eye(3) * 10
    wrapped = positions % 10
    np.testing.assert_allclose(whole_molecules(wrapped, bonds, box), positions, atol=1e-12)


def test_periodic_winding_ring_cannot_be_an_isolated_molecule():
    positions = np.array([[0, 0, 0], [3.3, 0, 0], [6.6, 0, 0]])
    with pytest.raises(ValueError, match="cannot be made whole consistently"):
        whole_molecules(positions, [(0, 1), (1, 2), (2, 0)], np.eye(3) * 10)


@pytest.mark.parametrize("box", CELLS)
def test_coimage_selection_preserves_order_and_boundary_partners(box):
    positions = np.array([[0.2, 0.2, 0.2], [1.2, 0.2, 0.2],
                          [1.1, 1.2, 0.2], [2.1, 1.2, 0.2], [3.1, 1.2, 0.2],
                          [8.0, 8.0, 8.0], [9.0, 8.0, 8.0]])
    bonds = [(0, 1), (2, 3), (3, 4), (5, 6)]
    selected = [3, 0, 2]  # index 4 is an MM cap partner on the ligand molecule
    shifts = np.array([[2, 0, 0], [2, 1, 0], [-1, 2, 0], [-1, 2, 1],
                       [-1, 2, 0], [1, 0, 0], [1, 0, 0]]) @ box
    wrapped = positions + shifts
    graph = MoleculeGraph(len(positions), bonds)
    imaged = coimage_selection(wrapped, selected, bonds, box, graph=graph)
    np.testing.assert_allclose(imaged[:5] - imaged[0], positions[:5] - positions[0], atol=1e-12)
    np.testing.assert_allclose(imaged[selected] - imaged[0], positions[selected] - positions[0], atol=1e-12)
    np.testing.assert_allclose(imaged[4] - imaged[3], positions[4] - positions[3], atol=1e-12)
    np.testing.assert_allclose(imaged[5:], wrapped[5:], atol=1e-12)
    np.testing.assert_array_equal(wrapped, positions + shifts)


def test_coimaging_has_identity_coordinate_jacobian_away_from_image_switches():
    box = CELLS[1]
    positions = np.array([[0.2, 0.1, 0.3], [1.1, 0.2, 0.3], [0.5, 1.2, 0.4]])
    positions[2] += box[1]
    bonds = [(0, 1)]
    baseline = coimage_selection(positions, [0, 2], bonds, box)
    displacement = np.array([[1, -2, 3], [2, 1, -2], [-3, 2, 1]]) * 1e-5
    changed = coimage_selection(positions + displacement, [0, 2], bonds, box)
    np.testing.assert_allclose(changed - baseline, displacement, atol=1e-12)


def test_no_box_keeps_original_cluster_geometry():
    positions = np.array([[0, 0, 0], [21, 0, 0]], dtype=float)
    np.testing.assert_array_equal(whole_molecules(positions, [(0, 1)], None), positions)
    np.testing.assert_array_equal(coimage_selection(positions, [0, 1], [], None), positions)
