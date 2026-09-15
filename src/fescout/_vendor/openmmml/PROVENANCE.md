# OpenMM-ML mechanical embedding backport

Upstream: [openmm/openmm-ml](https://github.com/openmm/openmm-ml), commit
[`5c78d5ab6843ed0dd024e50123771c482aee4700`](https://github.com/openmm/openmm-ml/commit/5c78d5ab6843ed0dd024e50123771c482aee4700).
The original MIT notices remain in both bundled Python modules.

| Original source | SHA-256 |
| --- | --- |
| `embeddings/mechanicalembedding.py` | `eecef97cd31e9c15a505459949fa0d8e43973e06aee3e81c900af1b6658c87f4` |
| `embeddings/utilities.py` | `8768a70baa8602de6d1afe3acb903ee1da6a992819d3f7645c01883517bda7a2` |
| `models/asepotential.py` | `78db3a59e8c0493422d010e43efdafdbcaaa5d79a144e4687e6a30f958a8950c` |

## Scope and changes

The bundled mechanicalembedding.py and utilities.py preserve the upstream
mechanical-embedding Hamiltonian, including its fixed-distance hydrogen caps,
bond/angle/torsion selection, periodic exception convention, and mlLongRange
handling. The adapter does not expose interpolation; that upstream code remains
in the source to make the backport comparison straightforward.

Local changes to the two upstream modules are limited to:

1. Import utilities through this private package, remove the unused embedding
   factory and base class (OpenMM-ML 1.7 lacks that plugin API). MechanicalEmbedding
   is invoked directly, without editing the installed package or its registries.
2. Read the element only for ML link parents, allowing elementless MM-only
   virtual sites. This is the utility portion of upstream contribution
   `7db684ca93c1a3fc568c5fe33bfb65eca9bad060`.
3. Pad the independent PME-subtraction force with neutral, zero-LJ particles after
   cap insertion, contribution `9ad7f2b8b640689d0227b40dec086c58540d54df`.

The FEScout adapter materializes ML indices once, avoiding the exhausted-iterator
constraint-removal defect represented by contribution
`60d95de` without altering installed OpenMM-ML code. It removes internal ML
constraints after the direct backport call, as the upstream public API does.

The small per-instance ASE adapter follows upstream ASEPotentialImpl's
ASE/energy/force unit conventions. It validates only selected atoms, handles the
full-state PythonForce API on OpenMM 8.5 and setParticles on newer OpenMM, always
transfers the live periodic cell, and sets ASE PBC independently of OpenMM PBC.
The optional coordinate transform must consist of locally constant lattice-vector
translations; no general coordinate transformation or derivative is inferred.
Charge and spin multiplicity use FEScout's existing ASE info convention.
Periodic isolated models automatically coimage selected components using cached
ML--ML and cap--parent connectivity. The periodic long-range path leaves ASE
coordinates periodic. Molecular boundary parents must be made whole by the caller
before OpenMM computes native link-site coordinates.

## Fixed and scaled link atoms

`link_mode="fixed"` retains the upstream `LocalCoordinatesSite` unchanged.
`link_mode="scaled"` constructs the same mechanical system, then replaces only
its appended link sites with `TwoParticleAverageSite(ML, MM, 1-g, g)`, where
`g = (radius_ML + radius_H)/(radius_ML + radius_MM)`. The radius table is the
pinned upstream `COVALENT_RADII`; C=75 pm and H=32 pm give C--C g=107/150
(approximately 0.7133333333333334). Each actual g and its boundary/cap indices
are recorded in the returned provenance. g is independent of coordinates.

Both installed-native and bundled-backport construction use this same local
post-construction override. Bonded terms, electrostatic exclusions, atom mapping,
particle masses and cap topology remain those of upstream mechanical embedding.
OpenMM distributes the link force to its real parents for the selected virtual
site definition. Fixed-distance overrides are rejected with scaled mode because
the requested length does not uniquely define the constant scale convention.

The post-construction override is a FEScout extension, not a claim that current
upstream exposes scaled links. No installed module or registry is modified.
The original vendored modules are unchanged by this option. A future upstream
API must be reviewed explicitly before replacing this bounded adapter.

Native selection tests for the public embedding/returnInfo API, the required
PythonForce subset API and the pinned upstream's OpenMM >=8.6.1 minimum. Systems
with MM-only elementless sites or periodic long-range subtraction plus link
sites take the corrected backport because the pinned native implementation
contains the defects above. This conservative routing can be relaxed only with
source review and regressions when upstream adopts the fixes. Native provenance
records hashes of the installed modules, since development OpenMM-ML still
reports version 1.7. The reference SHA is a source baseline, not a claim that an
arbitrary installed native module has that revision.

The Reference tests compare independent electrostatic systems and analytic
fixed-distance and scaled cap force projections, include finite-difference force
checks, confirm the different responses to stretching a boundary bond, and check
native/backport and periodic-image parity for both modes when supported.
These checks do not establish production MLIP accuracy or MD stability.

## Upstream license and ASE source attribution

The following notice also applies to the ASE bridge adapted from
`models/asepotential.py` (author Peter Eastman, copyright 2026 Stanford University
and the Authors):

```text
mechanicalembedding.py: Implements mechanical embedding.

This is part of the OpenMM molecular simulation toolkit originating from
Simbios, the NIH National Center for Physics-Based Simulation of
Biological Structures at Stanford, funded under the NIH Roadmap for
Medical Research, grant U54 GM072970. See https://simtk.org.

Portions copyright (c) 2026 Stanford University and the Authors.
Authors: Peter Eastman, Evan Pretti
Contributors:

Permission is hereby granted, free of charge, to any person obtaining a
copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the
Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE
USE OR OTHER DEALINGS IN THE SOFTWARE.
```
