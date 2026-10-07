# FEScape implementation

## Execution and data ownership

The OpenMM engine owns dynamics, while ASE calculators provide ML energies and forces.
MM, ML and ML/MM share the same engine/CV/state interface. `string`, `umbrella`, `ts`
and unbiased `md` use that interface; algorithms import heavy dependencies lazily.

A run specifies atom identities, an initial cell and coordinates, electronic state,
physical mode and calculator. MM/MLMM additionally require an AMBER parameter topology.
Pure ML accepts PDB/mmCIF atom identities without parameterization. MM virtual sites are
supported outside an ML region; pure ML and ML-region selections require physical atoms.

All public coordinates preserve original atom order. Link sites are internal to OpenMM;
window states store original-particle coordinates and cells, then reconstruct virtual
sites when restoring. Recorded frames retain their own cells for PMF candidate extraction
and committor shooting. `engine.json` records the resolved model and adapter implementation.

### Physical Hamiltonians and upstream ownership

`engine.mode: ml` uses OpenMM-ML `createSystem()` and an ASE calculator on all physical atoms.
The current cell and periodicity reach the calculator directly. No AMBER energy or constraints
are present. `mode: mm` uses the AMBER System unchanged. `mode: mlmm` requires a proper fixed subset.

Both ML/MM methods default to `link_mode: fixed` and also accept `scaled`.
`method: qmmm` uses the upstream mechanical embedding. Fixed placement uses fixed ML–H length, direction along the
ML–MM boundary bond, `LocalCoordinatesSite` force propagation, and upstream removal of the
bonded terms represented by the capped model. Default link distances use upstream covalent radii.
The boundary bond itself remains MM. The adapter consumes returned topology/index mappings.

`link_mode: scaled` changes only each appended cap to an OpenMM `TwoParticleAverageSite`.
Its weights are `(1-g, g)`, where `g=(R_ML+R_H)/(R_ML+R_MM)` uses the upstream covalent-radius
table. Link placement and force propagation therefore have the same Jacobian. All upstream
boundary terms, exclusions and topology mapping remain intact. Stable and development
installations use the same scaling operation. Fixed-distance per-link overrides are rejected
with scaled placement because they do not define a scale unambiguously.

With `ml_long_range: false` (default), the ML calculation is an isolated co-imaged capped model;
MM electrostatics between ML periodic images remain. `ml_long_range: true` is only appropriate
when the selected calculator supplies periodic, explicit long-range electrostatics: the ML model
then receives PBC and upstream subtracts the ML–ML PME contribution from MM. A finite receptive
field or emergent screened behavior does not make a model an Ewald/PME calculator.

Native embedding/returnInfo capability selects the installed implementation. Stable releases
without that API, MM extra-point cases, and the affected PME/link case use a bounded, fixed
upstream backport. Its MIT notice, source SHA and local corrections are recorded in
`src/fescape/_vendor/openmmml/PROVENANCE.md`. No installed package or global registry is patched.

`method: oniom` uses the same native/backported link-site builder and ASE bridge, with an isolated
high-level model. Fixed uses upstream covalent radii; scaled uses `r_H = r_ML + g (r_MM-r_ML)`
with the ASE covalent-radius ratio. Both coordinate and force transformations are owned by OpenMM
virtual sites. ONIOM supports multiple cuts to the same MM parent by calling the upstream site
builder per bond in that case. The low-level model contains only original selected particles,
without link H or new cap MM parameters. Its MM residual removes ML-internal bonded terms and primary-image ML–ML
nonbonded interactions before integration. This carved Hamiltonian retains the MM image/tail
conventions; it is not claimed to equal literal finite-cutoff PME minus NoCutoff for every
separation. All boundary-crossing bonded MM terms are retained. `ml_long_range: true` is rejected
for ONIOM. Full-topology molecular connectivity and real-ML-only image anchors define its
coimaging, including ML fragments connected through MM atoms. The scaled manual-force and
Reference-only explicit subtraction helpers are independent diagnostic oracles, not MD paths.

Appending neutral zero-LJ sites leaves MM pair interactions unchanged, but OpenMM's analytical
dispersion correction uses an `N/(N+1)` normalization involving all System particles. Both site-based
methods use that upstream convention. Relative to a calculation without cap particles, this can
shift a volume-dependent energy term (and the NPT volume weight), even with scaled links and
unchanged MM parameters. Force-equivalence tests separate that known tail shift from coordinate
derivatives; dispersion correction is not disabled or replaced by a local formula.

Charge and spin multiplicity describe the capped ML subsystem (the whole physical system in
pure ML). Electron-count parity is checked. Normal MM bonded terms retain whole-molecule
semantics; spatial CV forces use PBC. Each shot/window retains its own cell and original atom
order, with caps reconstructed internally.

## Spatial periodicity

CV geometry and geometric selectors use ASE minimum-image geometry, including triclinic
cells. Spatial PBC is distinct from torsion-coordinate wrapping in CV space. OpenMM distance,
distance-difference and torsion restraints use the same spatial periodicity as their readouts.
Normal MM bonds retain their original periodic flags and receive whole-molecule coordinates.

For an isolated ML model, molecular components are made whole and translated into nearby
images of the selected anchor component. This assumes a localized reactive region; a
cell-spanning or diffuse selection does not define an unambiguous isolated cluster.
An explicitly periodic ML model instead receives the current cell and PBC directly.

## Preparation and sampling

`md.preparation: mm` performs endpoint MM minimization, heating, NPT equilibration and
release. The ML region is held during ML/MM endpoint preparation; a pure MM run has no
ML-region hold. `md.preparation: input` imports prepared endpoints and records that no
preparation MD occurred. Pure ML uses this route by default; `md` can prepare endpoints
using the selected ML Hamiltonian.

Production defaults to NVT LangevinMiddle dynamics at 0.5 fs. NPT uses OpenMM's
MonteCarloBarostat, whose energy-based volume moves also work with ASE potentials.
ML/MM production uses no holonomic constraints and fully flexible water by default; pure MM keeps rigid water.
Cell support alone does not establish a potential's density or long-range accuracy.

SMwST updates a string using finite-lag mean swarm drift, then smooths/reparametrizes it.
Image-displacement convergence is an algorithmic diagnostic. Perpendicular drift is
reported separately, and an image with no accepted swarm trajectories cannot converge.

Umbrella windows use the configured scalar or per-CV force vector; per-window overrides
are applied identically by serial/parallel dynamics, saved window metadata and MBAR bias
energies. MBAR retains decorrelation and overlap checks. Disconnected windows are not
silently dropped. Scheduler preparation, window execution and collection are separate
operations with fingerprints binding samples to their actual bias and input states.

## Scientific interpretation

The maximum of a projected PMF is a candidate dividing surface, not an automatically
validated dynamical transition state. Gradient alignment with a path tangent is a path
condition and cannot replace committor analysis. The SMwST drift also depends on diffusivity
and finite lag, so it need not equal a free-energy gradient.

Committor shots restore positions and cell, remove CV bias and assign new velocities.
Outputs retain individual point estimates, Wilson intervals, censoring bounds and the
variation between points. An ensemble average of one half can hide a mixture of points
near zero and one. The software reports evidence without assigning automatic TSE validation.

The [full-enzyme eSEN-omol paper](https://arxiv.org/html/2609.09293v1) informs pure-ML
periodic sampling and heterogeneous umbrella strengths. Its reported setup uses ASE/PLUMED,
BayesWHAM and multiple convergence diagnostics; it does not validate the FEScape integrator,
ML/MM boundary model or committor criteria. FEScape's default estimator remains MBAR.
