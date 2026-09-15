"""Spatial periodic geometry, using row-vector cells and Angstrom coordinates.

ASE owns minimum-image geometry, including skew cells for which independent
fractional-coordinate rounding is insufficient. Molecular imaging here changes
coordinate images only; it does not change the periodic policy of MM forces.
"""
from __future__ import annotations

from collections import deque
from typing import Iterable

import numpy as np


def minimum_image(displacements: np.ndarray, box_ang: np.ndarray | None = None) -> np.ndarray:
    """Return shortest periodic vectors, or the input vectors when no cell is given.

    ``displacements`` has shape ``(..., 3)``. ``box_ang`` has shape ``(3, 3)``
    (one cell for all vectors) or ``(..., 3, 3)`` with leading axes broadcastable
    to the displacement axes. Cell vectors are rows. Every axis is periodic.
    """
    vectors = np.asarray(displacements, dtype=float)
    if vectors.ndim < 1 or vectors.shape[-1] != 3:
        raise ValueError("displacements must have shape (..., 3)")
    if box_ang is None:
        return vectors.copy()
    cell = np.asarray(box_ang, dtype=float)
    if cell.ndim < 2 or cell.shape[-2:] != (3, 3):
        raise ValueError("box_ang must have shape (..., 3, 3), with cell vectors as rows")
    if not np.isfinite(cell).all() or np.any(np.abs(np.linalg.det(cell)) < 1e-12):
        raise ValueError("box_ang must contain finite, nonsingular 3D cells")

    from ase.geometry import find_mic

    if cell.ndim == 2:
        if vectors.size == 0:
            return vectors.copy()
        return find_mic(vectors.reshape(-1, 3), cell, pbc=True)[0].reshape(vectors.shape)
    shape = np.broadcast_shapes(vectors.shape[:-1], cell.shape[:-2])
    vectors = np.broadcast_to(vectors, shape + (3,))
    cells = np.broadcast_to(cell, shape + (3, 3))
    out = np.empty(shape + (3,), dtype=float)
    for index in np.ndindex(shape):
        out[index] = find_mic(vectors[index], cells[index], pbc=True)[0]
    return out


class MoleculeGraph:
    """Reusable topology connectivity for whole-molecule coordinate imaging.

    ``bonds`` contains pairs of global, zero-based atom indices. Build this once
    and pass it to the imaging helpers when evaluating many frames.
    """

    def __init__(self, n_atoms: int, bonds: Iterable[tuple[int, int]]):
        self.n_atoms = int(n_atoms)
        pairs = sorted({tuple(sorted((int(i), int(j)))) for i, j in bonds})
        self.bonds = np.asarray(pairs, dtype=int).reshape(-1, 2)
        if self.bonds.size and (self.bonds.min() < 0 or self.bonds.max() >= self.n_atoms):
            raise ValueError("bond atom indices are outside the coordinate array")
        neighbors = [[] for _ in range(self.n_atoms)]
        for bond_index, (i, j) in enumerate(self.bonds):
            neighbors[i].append((j, bond_index, 1))
            neighbors[j].append((i, bond_index, -1))
        self.components = []
        self.walk = []
        seen = set()
        for root in range(self.n_atoms):
            if root in seen:
                continue
            seen.add(root)
            queue = deque([root])
            component = []
            while queue:
                i = queue.popleft()
                component.append(i)
                for j, bond_index, sign in neighbors[i]:
                    if j not in seen:
                        seen.add(j)
                        queue.append(j)
                        self.walk.append((i, j, bond_index, sign))
            self.components.append(np.asarray(component, dtype=int))


def whole_molecules(
    pos: np.ndarray,
    bonds: Iterable[tuple[int, int]],
    box_ang: np.ndarray | None,
    *,
    graph: MoleculeGraph | None = None,
) -> np.ndarray:
    """Return a copy with each topology-connected molecule made whole.

    Each molecule keeps the input image of its lowest-index atom. Bond vectors
    use the minimum image, so this is intended for finite molecules whose bonded
    neighbors belong to that image. A graph winding around the periodic cell
    cannot be made into one finite molecule; inconsistent ring closure raises.
    The returned array keeps every atom in its original order. No coordinates or
    force definitions supplied by the caller are modified.
    """
    positions = np.asarray(pos, dtype=float)
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape (N, 3)")
    result = positions.copy()
    if box_ang is None:
        return result
    if np.asarray(box_ang).shape != (3, 3):
        raise ValueError("whole_molecules needs one (3, 3) cell")
    graph = graph if graph is not None else MoleculeGraph(len(positions), bonds)
    if graph.n_atoms != len(positions):
        raise ValueError("molecule graph and positions have different atom counts")
    i, j = graph.bonds.T
    vectors = minimum_image(positions[j] - positions[i], box_ang)
    for parent, child, bond_index, sign in graph.walk:
        result[child] = result[parent] + sign * vectors[bond_index]
    if not np.allclose(result[j] - result[i], vectors, rtol=0.0, atol=1e-6):
        raise ValueError(
            "bond graph cannot be made whole consistently in this box; "
            "check connectivity and whether the molecule winds around the periodic cell"
        )
    return result


def coimage_selection(
    pos: np.ndarray,
    selected_atoms: Iterable[int],
    bonds: Iterable[tuple[int, int]],
    box_ang: np.ndarray | None,
    *,
    graph: MoleculeGraph | None = None,
) -> np.ndarray:
    """Make molecules whole and co-image selected molecules for an isolated model.

    The molecule containing the lowest selected atom index is the fixed anchor.
    Each other selected molecule is translated by a lattice vector so that its
    closest selected-atom pair with the anchor uses the minimum image. Entire
    molecules move, including any MM partners used to construct boundary caps.
    Unselected molecules are only made whole. The output is a full-system copy,
    preserving global atom order; index it with the caller's selected-atom list.

    This defines a compact isolated-cluster image convention, not a periodic ML
    model. Image choices are piecewise constant and may switch at image ties;
    diffuse or cell-spanning clusters need a different physical model.
    """
    positions = np.asarray(pos, dtype=float)
    graph = graph if graph is not None else MoleculeGraph(len(positions), bonds)
    result = whole_molecules(positions, bonds, box_ang, graph=graph)
    selected = np.asarray(sorted(set(int(i) for i in selected_atoms)), dtype=int)
    if selected.size and (selected.min() < 0 or selected.max() >= len(result)):
        raise ValueError("selected atom indices are outside the coordinate array")
    if box_ang is None or not selected.size:
        return result
    selected_set = set(selected)
    components = [(component, np.asarray([i for i in component if i in selected_set], dtype=int))
                  for component in graph.components]
    components = [(component, subset) for component, subset in components if len(subset)]
    anchor = next(subset for _, subset in components if selected[0] in subset)
    for component, subset in components:
        if selected[0] in subset:
            continue
        delta = result[subset, None, :] - result[anchor, :]
        mic = minimum_image(delta, box_ang)
        pair = np.unravel_index(np.argmin(np.sum(mic * mic, axis=-1)), mic.shape[:-1])
        result[component] += mic[pair] - delta[pair]
    return result
