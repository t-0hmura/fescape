"""Build a fixed reaction-coordinate string for `fescout umbrella` from CV-space waypoints.

The umbrella method does NOT optimize the path; the user defines it in CV space:

    reaction_path:
      segments:
        - {from_cv: [1.43, 3.30], to_cv: [2.80, 1.54], n_windows: 16}   # R -> (I or P)
        - {from_cv: [2.80, 1.54], to_cv: [1.20, 2.90], n_windows: 16}   # I -> P  (multi-step)

A single segment is a concerted reaction; several segments chain through intermediates (multi-step).
Each segment is sampled with ``n_windows`` umbrella windows linearly interpolated in CV space; the shared
intermediate point between consecutive segments is not duplicated. ``segment_bounds`` marks where each
segment ends (image indices), so a multi-step PMF can be split into one barrier/TS per step.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np


def build_fixed_string(reaction_path: dict, periods, z_react: Optional[np.ndarray] = None,
                       z_prod: Optional[np.ndarray] = None):
    """Return (String, segment_bounds). segment_bounds[i] = index one past the last image of segment i."""
    from swarmfes.string import String

    segments = (reaction_path or {}).get("segments")
    if not segments:
        if z_react is None or z_prod is None:
            raise ValueError("reaction_path needs 'segments' (CV waypoints) or resolvable endpoint CVs")
        n = int((reaction_path or {}).get("n_windows", 16))
        segments = [{"from_cv": list(np.asarray(z_react, float)),
                     "to_cv": list(np.asarray(z_prod, float)), "n_windows": n}]

    images: List[np.ndarray] = []
    bounds: List[int] = []
    for si, seg in enumerate(segments):
        a = np.asarray(seg["from_cv"], float)
        b = np.asarray(seg["to_cv"], float)
        if a.shape != b.shape:
            raise ValueError(f"segment {si}: from_cv/to_cv shape mismatch {a.shape} vs {b.shape}")
        n = int(seg.get("n_windows", 16))
        if n < 2:
            raise ValueError(f"segment {si}: n_windows must be >= 2")
        # periodic-aware delta so a torsion segment crossing the +-pi seam follows the SHORTEST arc
        # (plain b-a would sweep the long way around through 0); matches String.linear / cvset.diff.
        per = np.asarray(periods, float)
        delta = b - a
        finite = np.isfinite(per)
        if finite.any():
            p = per[finite]
            delta[finite] = (delta[finite] + p / 2.0) % p - p / 2.0
        ts = np.linspace(0.0, 1.0, n)
        pts = a[None, :] + ts[:, None] * delta[None, :]
        if si > 0:
            # segment i must START where segment i-1 ENDED — the shared intermediate is then dropped
            # exactly once. A mismatch means the chain is discontinuous and dropping pts[1:] would
            # silently delete a real waypoint, so reject it instead.
            prev_to = np.asarray(segments[si - 1]["to_cv"], float)
            gap = a - prev_to
            if finite.any():
                pf = per[finite]
                gap[finite] = (gap[finite] + pf / 2.0) % pf - pf / 2.0
            if not np.allclose(gap, 0.0, atol=1e-6):
                raise ValueError(
                    f"segment {si}: from_cv {a.tolist()} does not match segment {si - 1} to_cv "
                    f"{prev_to.tolist()}; consecutive segments must be continuous (share the intermediate).")
            pts = pts[1:]   # drop the intermediate shared with the previous segment's end
        images.extend(pts)
        bounds.append(len(images))
    return String(np.asarray(images, float), periods=periods), bounds


def initial_string_from_structures(struct_paths: List[str], cvset, topology: str, n_images: int):
    """Initial `string` path through several structures (R, intermediates…, P) of the same topology.

    Each structure's CV vector is an anchor; ``n_images`` points are placed at equal arc length along the
    piecewise-linear (periodic-aware) path through the anchors. SMwST then optimizes from this guess —
    intermediate structures give a much better start for a multi-step reaction than a straight R->P line.
    """
    from swarmfes.config import read_positions_ang
    from swarmfes.string import String

    anchors = np.array([cvset.value(read_positions_ang(p, topology)) for p in struct_paths], float)
    if anchors.shape[0] < 2:
        raise ValueError("need at least 2 structures (reactant and product) for the initial path")
    segs = cvset.diff(anchors[1:], anchors[:-1])               # (n_anchor-1, nCV), periodic-aware
    seglen = np.linalg.norm(segs, axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seglen)])
    total = float(arc[-1])
    targets = np.linspace(0.0, total, int(n_images))
    images = []
    for t in targets:
        j = int(np.searchsorted(arc, t, side="right") - 1)
        j = min(max(j, 0), len(anchors) - 2)
        f = (t - arc[j]) / (seglen[j] if seglen[j] > 1e-9 else 1.0)
        images.append(anchors[j] + f * segs[j])                # periodic segment from the wrapped diff
    return String(np.asarray(images, float), periods=cvset.periods)
