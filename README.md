# FEScape

English | [日本語](https://github.com/t-0hmura/fescape/blob/master/README.ja.md)

Molecular dynamics and reaction free-energy sampling with MM-only, ML-only, ML/MM, QM-only, QM/MM Hamiltonians.

`string` optimizes a path with swarms of trajectories; `umbrella` samples a fixed path. Both use
umbrella sampling and MBAR to produce a PMF and candidate barrier structures. `ts` measures
committors from unbiased trajectories. The [`committor` workflow guide](https://github.com/t-0hmura/fescape/blob/master/docs/sampling.md) explains
configuration selection, a preview of the shooting budget, resuming a run, and interpreting the results.

## Pipeline

fescape runs optional **MM endpoint preparation** (`minimize → equilibrate → release`, OpenMM, full PME box) and then a reaction free-energy method. `string` and `umbrella` sample MBAR CVs at `sample_stride`, record TS
structures at `record_stride`, and leave costly energy readback off unless `energy_stride` is set.

| command | what it does |
|---|---|
| `fescape string`   | SMwST optimizes the path, then umbrella/MBAR → PMF + TS. Optional `intermediates:` give an initial path through several structures (multi-step); `--phase prepare/window/collect` supports scheduler arrays. |
| `fescape umbrella`  | PMF along a **fixed** reaction coordinate you define in CV space. `--phase prepare/window/collect` supports one scheduler-array task per window; default `full` is unchanged. |
| `fescape ts` | Pointwise committor estimates, confidence intervals and censoring diagnostics for candidate structures; `n_shot_points>1` samples a distribution. |

The MM preparation and the FES methods run on OpenMM, with the SMwST, umbrella/MBAR and committor
algorithms built in ([DESIGN.md](https://github.com/t-0hmura/fescape/blob/master/docs/DESIGN.md)).

> **Choosing `intermediates` / `reaction_path`.** The initial path passes through the given CV waypoints or
> intermediate structures (periodic CVs are handled). `string` intermediates should therefore be low-energy
> reaction intermediates on the **same topology**, and `umbrella` segments should follow a reasonable route in
> CV space. A high-energy or strained waypoint gives a strained initial path, and the chained equilibration
> can diverge; the error message names the failing image. For a two-state reaction without an intermediate,
> omit `intermediates` and let `string` build the direct path.

## System preparation from a PDB

fescape starts from an **MD-ready** system and does not build boxes or assign force-field parameters.
A typical route from a raw PDB is:

1. **Parameterize + solvate** the reactant complex (e.g. with AmberTools `tleap`): protein FF (ff14SB) + ligand FF (GAFF2 from an antechamber `mol2` + `frcmod`), a periodic
   water box, and neutralizing ions → one `complex.parm7` + `reactant.rst7`.
2. **Make the product endpoint on the *same* topology**: generate the product geometry (same atoms,
   reacted coordinates) as `product.rst7` — e.g. remap the product structure onto the solvated box,
   keeping the water/ions and swapping only the solute coordinates. **R and P must share `complex.parm7`.**
3. **Pick the reaction coordinate**: the CV atom pairs whose distance changes most between R and P (a
   forming bond shrinks, a breaking bond grows) and the ML region (the reactive atoms treated by the MLIP or DFT).

Then hand `complex.parm7`, `reactant.rst7`, `product.rst7` to fescape.

## Install

FEScape requires Python 3.12 or later. Use a separate environment for each ML backend:

- `environment.yml` — **MACE** (its required e3nn version).
- `environment-uma.yml` — **UMA** (FAIR-Chem's supported NumPy/PyTorch versions; UMA weights need a HuggingFace token).
- `environment-orb.yml` — **ORB** (its required nvalchemi-toolkit-ops version).
- `environment-qm.yml` — **gpu4pyscf DFT** for QM-only and QM/MM dynamics (CUDA GPU only).

MACE and UMA require different e3nn versions. Current UMA and ORB releases also require incompatible
nvalchemi-toolkit-ops versions. These files install the current supported dependencies through pip;
the backend's dependency constraints determine which transitive versions can coexist.

A pure-`mm` run works in any of these environments. The environment files install the checkout in
editable mode, so run them from a clone:

```bash
conda env create -f environment.yml     # or environment-uma.yml / environment-orb.yml
```

Without a clone, install the CUDA OpenMM extra and then fescape from PyPI with the extras you need
(shown here for MACE):

```bash
pip install "openmm[cuda13]>=8.6.1"
pip install "fescape[md,mace]"
```

For gpu4pyscf DFT, use the `qm-cuda13` extra (`qm-cuda12` for a CUDA 12 stack), e.g.
`pip install "fescape[md,qm-cuda13]"`.

PyPI's OpenMM 8.6.1 wheels for Linux need glibc 2.34 or later (Ubuntu 22.04, RHEL 9 or newer). On an older
system such as RHEL 8, install OpenMM from conda-forge first, then fescape with pip:

```bash
conda create -n fescape -c conda-forge python=3.12 "openmm>=8.6.1" cuda-version=12.9 pip
conda activate fescape
pip install "fescape[md,mace]"   # gpu4pyscf: "fescape[md,qm-cuda12]"
```

The environment files select OpenMM's CUDA 13 plugin, matching the current PyTorch GPU stack.
Check that your NVIDIA driver supports that stack. For a CPU installation, use
`pip install ".[md]"`; for a different supported CUDA stack, install OpenMM's matching CUDA extra.
The plain OpenMM wheel provides OpenCL, CPU and Reference. Verify the chosen platform with
`python -m openmm.testInstallation`.

On Linux GPU environments, expose the pip-installed CUDA compiler libraries before starting OpenMM:

```bash
export LD_LIBRARY_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -m openmm.testInstallation
```

## Usage

```bash
fescape init -o system.yaml       # write a template config (shows reaction_path / committor blocks)
# edit system.yaml: topology/reactant/product, ml_region, cvs, md/engine/...

fescape string   -c system.yaml   # MM prep -> SMwST -> umbrella/MBAR -> PMF + TS
fescape umbrella -c system.yaml   # MM prep -> umbrella along your fixed reaction coordinate -> PMF + TS
fescape ts       -c system.yaml   # assess candidate TS ensembles (alias: fescape committor)

fescape status -c system.yaml     # per-stage completion (fingerprint-aware: stale stages read pending)
fescape run -c system.yaml        # same as fescape string; umbrella and ts are separate commands
```

FES pipeline commands are **restart-safe** and **idempotent**: a stage is re-run only if its output is missing or
its fingerprint (the config that affects it + its inputs + its upstream stage) changed. Editing
`fes.window_steps`, a CV, an endpoint, or the topology therefore invalidates that stage and everything
downstream — including the other FES method and the committor, which share the MM prep. Per-stage commands
(`fescape minimize/equilibrate/release/swarm`) run one stage each and are idempotent unless `--force`.

For scheduler arrays, split either method into one serial preparation, independent zero-based window
tasks, and one collection pass. For `string`, preparation includes the SMwST path optimization:

```bash
fescape umbrella -c system.yaml -w run --phase prepare
fescape umbrella -c system.yaml -w run --phase window --window "$WINDOW_INDEX"
fescape umbrella -c system.yaml -w run --phase collect

fescape string -c system.yaml -w run --phase prepare
fescape string -c system.yaml -w run --phase window --window "$WINDOW_INDEX"
fescape string -c system.yaml -w run --phase collect
```

Each array task must receive exactly one scheduler-visible GPU through `CUDA_VISIBLE_DEVICES` or
`NVIDIA_VISIBLE_DEVICES`; use `fes.max_workers: 1` and omit `fes.gpu_ids` (or set `[0]`, the visible
logical device). A window publishes its generation-bound completion marker only after its requested
steps and payloads finish. Its marker also fingerprints that window's force/equilibration/stride
protocol, so changing `window_steps_by_index` for one index invalidates only that window while retaining
the preparation and unaffected windows; changing a global production setting invalidates every affected
marker. Collection rejects missing, stale, or partial array output. Analysis-only settings such as
`n_bins_s` reuse the samples. A single-node full run can instead set `fes.max_workers > 1` to fan
production windows across its visible GPUs.

### Output

Stages write next to the config. The main result is the **PMF barrier** printed as
`[string]/[umbrella] PMF barrier = X kcal/mol` (also in `fes.npz`), and the artifacts are:

| path | what |
|---|---|
| `a_min/`, `b_eq/`, `c_release/` | MM-prep endpoint structures (`{R,P}/…rst7`); `md.preparation: input` copies the prepared inputs |
| `d_swarm/` (string) · `d_umbrella/` (umbrella) | `fes.npz` (PMF `F_s`, `dF_s`, CV grid, MBAR diagnostics), `string_final.npy`, `pmf.png`/`fes_2d.png`, `sampling.md`, `engine.json` (resolved model and settings), `<method>.nc`/`.npz` recordings when `record_stride > 0`, and candidate `ts.rst7` (single barrier) or `ts_1.rst7, ts_2.rst7 …` (multi-step) with `ts_meta.json`. String adds `convergence.png` and `smwst/`; umbrella adds `seed_diagnostics.npz` |
| `d_committor/` (`ts`) | `plan.json` (selected structures and shooting budget, also from `--dry-run`), `committor.json`, `committor.md`, `committor_<method>_<ts>.png`, `checkpoints/` |
| `.fescape/manifest.json` | stage fingerprints used by `status` |

`fescape status -c system.yaml` prints per-stage completion. The template defaults are production-scale:

| Stage | Maximum MD steps | Aggregate time at 0.5 fs |
|---|---:|---:|
| String swarm | `60 × 16 × (2000 + 20 × (2000 + 20)) = 40,704,000` | 20.35 ns |
| Stationary umbrella windows | `16 × (20,000 + 200,000) = 3,520,000` | 1.76 ns |

String seed initialization adds `16 × (2000 + 2000) = 64,000` steps (0.032 ns).
Both methods print their MD-step plan at start; early convergence can stop the string stage sooner.
For a functional check, reduce `smwst.n_iterations`, `swarm.*` and `fes.window_steps` explicitly.
Check convergence with the sampling support and block estimates in `sampling.md`.

### Config (`system.yaml`)

| key | meaning |
|---|---|
| `topology` / `reactant` / `product` | MD-ready `parm7` + the two endpoint `rst7` (same topology) |
| `ml_region` | the reactive region (treated by the MLIP or DFT); omit for a pure-`mm` run. A list of 0-based indices, or a selector: `{amber_mask}` / `{residues}` / `{ligand: true}` (the substrate) / `{resname: [...]}` / `{within: X, of: <selector>}` (pocket) / `{model_pdb: ml.pdb}`. Add `exclude_backbone: true` to keep only side chains — see **ML region** below |
| `cvs` | collective variables (`distance` / `distance_difference` / `torsion`) |
| `restraint_force_k` | string/swarm and finite-temperature seed-preparation restraint (kcal/mol per CV-unit²) |
| `md.*` | MM prep — `minimize` / `equilibrate` (NVT→NPT descending restraints) / `release` |
| `md.freeze_ml_region` | freeze the reactive region (mass 0) through **all** of MM prep so only the solvent relaxes (default `true`); pure-MM prep would otherwise collapse a not-yet-formed bond to the MM equilibrium length. `false` uses a soft `md.ml_restraint_k` restraint instead |
| `md.restraints` | optional distance restraints during MM prep — `[{atoms: [i,j], k, r0?}]`; `r0` defaults to each endpoint's own input distance |
| `engine` | `mlip` (`mace`\|`uma`\|`orb`\|`dft`\|`mm`), `method` (`oniom`\|`qmmm`), `embedding` (`auto`\|`mechanical`\|`electrostatic`), `ml_model`, `charge`/`spin` (ML-region total), `precision`, `mlip_compile`, `mace_cueq`, `uma_nitro`, `md_precision`, `platform`, `temperature_K`, `dft` (gpu4pyscf settings) — see **Backends** and **QM with gpu4pyscf** below |
| `engine.constraints` / `engine.rigid_water` | ML/MM production defaults to `constraints: None` and `rigid_water: auto` (= `false` for ML/MM and ML); all water is flexible at the default 0.5 fs timestep. `auto` keeps rigid water in pure MM. Explicit values are honored, recorded in `engine.json`, and warn in ML/MM. MM endpoint prep (`md.*`) uses SHAKE and rigid water at 2 fs by default. String/umbrella results sampled under the former rigid-water default must be rerun before shooting with the new default |
| `swarm.initialize_method` | seed preparation; default `steered_md`, while `minimize` is an explicit alternative |
| `swarm.equil_steps` / `n_swarm` | restrained equilibration per starting configuration and trajectories per image; each trajectory equilibrates its own configuration before release, totaling `(n_swarm + 1) * equil_steps` restrained steps per image per iteration |
| `swarm.steer_steps` / `steer_stages` | finite-temperature target ramp before exact-center seed equilibration |
| `swarm.seed_check_stride` / `seed_max_spacing_fraction` | achieved-CV measurement cadence and maximum error as a fraction of local window spacing |
| `fes.window_force` | production umbrella force constant; calibrated separately from seed preparation |
| `fes.window_force_by_index` | optional `{window_index: scalar_or_CV_vector}` bias overrides, shared by sampling and MBAR |
| `fes.window_steps_by_index` | optional `{window_index: steps}` overrides for extending only deficient windows |
| `fes.decorrelate` / `min_effective_samples` | discard equilibration/correlation and require independent support per window |
| `fes.min_neighbor_overlap` | minimum of both directions of each first off-diagonal MBAR overlap pair |
| `fes.require_internal_maximum` | require every reaction segment's PMF to turn over before its sampled endpoint |
| `smwst` / `swarm` / `fes` | remaining string-method / swarm / umbrella-MBAR sampling parameters |
| `reaction_path.segments` | `umbrella`: fixed CV-space path (`from_cv`/`to_cv`/`n_windows`) |
| `intermediates` | `string`: optional initial-path structures (same topology) |
| `committor.basin_R/basin_P` | `ts`: CV-space basin predicates + `n_shots` / `n_shot_points` / `max_steps` |

The `engine`/`smwst`/`swarm`/`fes` blocks are the engine's own parameters; `md.*`, `reaction_path`,
`committor`, `intermediates` are fescape's. The MBAR analysis temperature follows `engine.temperature_K`.
The bias is `0.5 k (q - q0)^2` for distance and distance-difference CVs (k in kcal/mol/Å²), and
`k (1 - cos(θ - θ0))` for torsions (k in kcal/mol, curvature k at the minimum). MBAR uses the same expressions.

### Backends

Every ML backend is built as an energy+forces ASE calculator and driven inside the periodic OpenMM box
through fescape's own per-step `openmm.PythonForce`. The model families are the **OMol25-domain** foundation MLIPs, so a
charged active site (e.g. the −2 chorismate or +1 SAM) is *in domain* — set `engine.charge`/`engine.spin`
to the ML region's total charge and multiplicity (the model reads them each step via `atoms.info`).

The default `method: oniom, embedding: mechanical` is evaluated through symbolic MM cancellation, avoiding
the large intermediate `MM(real) − MM(model)` forces of literal subtractive ONIOM. `method: qmmm` exposes the
upstream link-H mechanical embedding. Both support fixed/scaled links. MLIPs use mechanical embedding;
`mlip: dft` adds electrostatic embedding (see **QM with gpu4pyscf**).

| `mlip` | library | default `ml_model` (selectable) | default `precision` |
|---|---|---|---|
| `mace` | mace-torch | `MACE-OMOL-0` (also `off:small…`, `mp:medium`, a local `.model`) | `fp32` |
| `uma` (default) | fairchem-core | `uma-s-1p2` (also `uma-s-1p1`, `uma-m-1p1`) — needs a HuggingFace token | `fp32` |
| `orb` | orb-models | `orb_v3_conservative_omol` (conservative models only) | `fp32` |
| `dft` | gpu4pyscf | `wb97m-v/def2-svp` (any `functional/basis`) | `fp64` |
| `mm` | — (pure MM) | — | — |

When `engine.mlip` is omitted, fescape uses `uma` (`uma-s-1p2`).

- **`precision`** (MLIP model precision): `auto` \| `fp32` \| `fp64`. **`auto` = `fp32` for every MLIP** (`dft` runs in `fp64`).
  The MLIP forward pass dominates the per-step cost (the PythonForce bridge and the MM box take about 5–9 %
  of a step). **fp32 runs the forward pass about 1.6× (MACE-OMOL) to 2.3× (ORB) faster** than fp64, with
  force errors of 0.002 % (MACE) and 0.045 % (ORB) of the maximum force. fescape computes no
  finite-difference Hessian, so fp32 is the MD default; set `engine.precision: fp64` for a higher-precision
  forward pass. In both cases **keep `engine.md_precision: auto` (= double)**: the model precision and the
  OpenMM integrator precision are independent, and double-precision integration prevents NaN in ML/MM MD.
- **`md_precision`** (OpenMM *platform* precision, separate from the model precision): `auto` \| `double` \|
  `mixed` \| `single`. `auto` = `double` for an ML/MM run (mixed and single precision produce NaN in ML/MM
  MD) and `mixed` for a pure `mm` run.
- **MLIP kernels** (same model precision): `mace_cueq: auto` runs MACE with NVIDIA cuEquivariance kernels on
  CUDA when `cuequivariance-torch` and its CUDA ops are installed (the `mace` extra installs them); `true`
  requires them and `false` turns them off. UMA runs with merged mixture-of-linear-experts weights and without
  activation checkpointing. `uma_nitro: true` turns on FAIR-Chem's Nitro kernels for `ml_model: uma-s-1p2p1`;
  they use TF32 matrix multiplication, so `uma_nitro` is off by default. For a 151-atom ML region in water
  on an RTX A4000, an fp32 ML/MM step takes 69 ms instead of 177 ms with MACE-OMOL and 54 ms instead of 122 ms
  with UMA, compared with fescape 0.1.0, and the ML forces agree within 6×10⁻⁶ eV/Å. Nitro shortens the UMA
  step from 54 to 36 ms, with force deviations up to 6×10⁻⁴ eV/Å.
- **`mlip: mm`** runs the whole box at the AMBER (MM) level — no ML region, no ML env needed — for a system
  too large for an ML region or a purely conformational free energy along the CVs. The MM topology is fixed,
  so an `mm` run **cannot make or break a bond**.

### QM with gpu4pyscf

`engine.mlip: dft` replaces the MLIP with gpu4pyscf density functional theory on a CUDA GPU.
`engine.mode: ml` runs QM-only dynamics and `mode: mlmm` runs QM/MM; `ml_region`, `charge`, `spin`
and the link-H boundary work as for an MLIP. `engine.ml_model` gives the level of theory as
`functional/basis` (default `wb97m-v/def2-svp`), and a multiplicity above 1 uses unrestricted Kohn–Sham.

QM/MM defaults to **electrostatic embedding** (`embedding: auto`): the QM density and nuclei interact
with every MM charge of the periodic box through gpu4pyscf's Ewald QM/MM
([Li and Chan, *J. Chem. Theory Comput.* 2025](https://doi.org/10.1021/acs.jctc.4c01698)).
The MM NonbondedForce keeps the QM–MM Lennard-Jones terms and all MM–MM terms. QM atoms carry no MM
charge, and each MM atom bonded to the QM region passes its charge in equal shares to its bonded MM
neighbours in the same residue. `embedding: mechanical` leaves the MM charges out of the QM calculation,
as for an MLIP.
Bonded terms follow `method` (`oniom` or `qmmm`) in both embeddings.

Without a box, QM-only dynamics treats an isolated molecule or cluster. An implicit solvent can surround
it: `dft: {solvent: water}` uses SMD, and `solvent_model: pcm` uses C-PCM with the solvent's dielectric
constant. QM/MM, whose solvent is explicit MM water, and periodic runs reject `solvent`.

With a box, QM-only dynamics runs periodic DFT at the Γ point, and `ml_model` must be given explicitly.
gpu4pyscf 1.9.3 has no periodic gradient for VV10 nonlocal correlation (as in ωB97M-V) or for a
dispersion correction (`-d3bj`, `-d4`), so fescape stops when `ml_model` is omitted or contains either.
HF and GGA, meta-GGA and hybrid functionals work. Use a GTH basis with its pseudopotential, such as
`ml_model: pbe/gth-dzvp` with `dft: {pseudo: gth-pbe}`: an all-electron basis such as def2-SVP ran out
of GPU memory (16 GB) even for a water dimer. With the default `density_fit: auto`, a functional without
exact exchange uses multigrid integration, and HF and hybrids use density fitting. For 11 water molecules
in a 7.5 Å box on an RTX 5080, one energy and force evaluation took 2.4 s with PBE and 240 s with PBE0.

```yaml
engine:
  mode: mlmm
  mlip: dft
  ml_model: wb97m-v/def2-svp
  charge: 0
  spin: 1
  dft:                       # optional; defaults shown
    density_fit: auto        # on; for a periodic cell, see above
    conv_tol: 1.0e-10        # Hartree
    conv_tol_grad: 1.0e-6
    dm_extrapolation: aspc   # initial density from the previous four steps | previous | none
    mm_charges: gaussian     # Gaussian MM charges with covalent-radius widths | point
    rcut_hcore_ang: auto     # exact MM potential radius; auto = QM radius + 10 Å (≥ 12 Å)
```

The SCF and Ewald defaults follow Li and Chan (2025). Each periodic image of the QM region must lie
farther than `rcut_hcore_ang` from the QM centre; fescape stops with a message otherwise. The run also
stops when the SCF converges from neither the extrapolated nor a fresh initial density.

### ML region

`ml_region` is the set of atoms the MLIP or DFT treats. Give it explicit 0-based indices, or let fescape resolve a
selector against the topology and endpoint geometries (their fixed sorted union):

| `ml_region` | selects |
|---|---|
| `[12, 13, 40, ...]` | those exact 0-based atoms |
| `{amber_mask: ":352"}` / `{residues: [8, 9]}` | a ParmEd mask / 1-based **sequential** residue positions |
| `{ligand: true}` | the substrate — every residue that is not a standard amino acid / ion / water |
| `{resname: [SAM, GPP]}` | residues by name |
| `{within: 3.0, of: {ligand: true}}` | whole residues with any atom within 3 Å of the center (`of` = any selector above; default `{ligand: true}`) |
| `{model_pdb: ml.pdb}` | atoms matching a carved ML-region PDB, by coordinate proximity to the reactant |

Add **`exclude_backbone: true`** to drop protein main-chain atoms so only side chains are ML (PRO/HYP keep
their ring). Each protein cut then moves from a polar peptide C–N bond to a **Cα–Cβ** C–C bond, capped for
the ML potential by a **link-H** (fixed by default, or scaled; forces are
propagated to both real parents). `engine.charge`/`spin` describe the ML region **including** each link-H (one added electron
apiece — an odd cut count flips the spin parity, checked at load). Boundary bonds are checked: a non-C–C cut
**warns** (it runs, but is poorer QM/MM practice), a cut through a bond to H **errors**. ML-region selections containing MM virtual sites are rejected by the CLI; MM-region virtual sites remain supported.

### Running across GPUs / drivers / CPU

The MM box (OpenMM) and the MLIP (torch) choose their device **independently**, so the box can run
on the OpenMM OpenCL platform while the MLIP runs on torch-CUDA on the same GPU. `engine.platform: auto`
(the default) tries CUDA → OpenCL → CPU and **probes one force evaluation** on each, so a GPU whose driver
is older than the CUDA toolkit (the OpenMM `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`, which surfaces at the first
kernel launch, not at context creation) falls back to OpenCL automatically instead of crashing. The probe
evaluates forces only. OpenMM's energy minimizer loads an additional kernel module, so on some nodes with
old drivers the MM-prep `minimize` can still fail with the PTX error after the probe passes. Set
`engine.platform: OpenCL` on such nodes; OpenCL compiles kernels for each device and has no PTX-version issue.

| node | GPU / driver | OpenMM platform | `engine` |
|---|---|---|---|
| new-driver GPU | driver supports the installed CUDA 13 runtime from `openmm[cuda13]` | CUDA | `platform: auto` |
| old-driver GPU | driver predates the CUDA 13 runtime, e.g. a CUDA 12 driver; `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | OpenCL | **pin `platform: OpenCL`** (auto-fallback may not catch the minimize kernel); `md_precision: auto` (= double) |
| Blackwell (sm 120) | compatible CUDA driver and a torch build with sm_120 kernels (else "no kernel image" — fescape warns) | CUDA | `platform: auto` |
| no GPU / laptop | — | CPU | defaults fall to CPU; to force CPU on a GPU box set `engine: {platform: CPU, device: cpu}` |

Check [NVIDIA's driver/runtime compatibility requirements](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html)
and the installed runtime; PTX kernel requirements can be stricter than minor-version compatibility.

If a stage is interrupted (e.g. by a transient OpenCL crash), run the same command again; the fingerprint
manifest skips completed stages.

MLIP dynamics use the selected accelerator. MBAR/PMF uses CPU by default (`fes.mbar_device: auto`) because
the solve is small and this avoids CUDA-driver and MLIP-VRAM contention at finalization. Set
`fes.mbar_device: gpu` only on a validated CUDA/JAX stack; XLA preallocation is disabled for that opt-in
path.

MBAR finalization is fail-closed. It writes no `fes.npz` or TS artifact when any window has too few
decorrelated samples, either direction of a neighboring overlap pair is below the configured threshold,
the populated PMF contains an internal hole, or a declared reaction segment still peaks at its endpoint.
Extend or refine the failing windows or path and collect again; do not relax these checks to obtain a barrier.

## Modeling modes

| `engine.mode` | Hamiltonian | Input |
|---|---|---|
| `mm` | AMBER force field with PME | Parameter topology and periodic coordinates |
| `ml` | ML calculator for every physical atom, with the current periodic cell; QM-only for `mlip: dft` | PDB/mmCIF or topology plus coordinates; explicit total charge |
| `mlmm` | Mechanical embedding of a fixed ML subset in AMBER/PME; QM/MM with electrostatic embedding for `mlip: dft` | Parameter topology, coordinates and `ml_region` |

`mode: auto` selects MM for `mlip: mm`, otherwise ML/MM. Pure ML adds no MM nonbonded terms,
MM constraints or MM virtual sites. An input containing extra-point particles must be converted to
physical atoms with corresponding CV indices before selecting pure ML.

For ML/MM, both `method: oniom` (default) and `method: qmmm` support
`link_mode: fixed` (default) and `link_mode: scaled`.
Fixed placement retains the upstream ML–H distance; scaled placement uses a constant fraction
of the ML–MM displacement. Link-capable development
installations use native link-site construction; stable OpenMM-ML installations use the included
upstream backport. Both modes use OpenMM virtual sites for cap placement and force propagation.
`oniom` retains all boundary-crossing MM bonded terms; `qmmm` uses the upstream cap-based
removal rules. Their boundary and periodic conventions are described in [DESIGN.md](https://github.com/t-0hmura/fescape/blob/master/docs/DESIGN.md).

Spatial CVs, bias forces and geometric selections use the simulation cell. Bonded molecules are
made whole before MM evaluation, and isolated ML components are co-imaged. Periodic ML receives
the current cell on every evaluation. Molecular imaging does not change normal MM bonded-force flags.

```yaml
engine:
  mode: mlmm
  method: oniom           # oniom | qmmm
  link_mode: fixed        # fixed | scaled
```

For `qmmm`, scaled placement uses `g = (R_ML + R_H)/(R_ML + R_MM)` from the pinned
upstream radius table, with `r_H = (1-g) r_ML + g r_MM`. OpenMM propagates forces using
the same weights. `oniom` uses the same scaled virtual-site implementation with ASE covalent
radii. Fixed distances use the upstream radius table in both modes; for a carbon parent the
default C–H distance is 1.07 Å. The selected mode and per-link distances/scales are recorded
in calculation provenance. Low-level MM models do not contain link H or require cap parameters.

`engine.ensemble` selects `nvt` (default) or `npt`; NPT uses OpenMM's Monte Carlo barostat.
Reactive ML dynamics defaults to 0.5 fs and Langevin friction 1 ps⁻¹. Validate timestep and ensemble
for the chosen potential and system.

For ML-only sampling, `md.preparation: auto` imports prepared endpoints without MM preparation.
Use `fescape md` to minimize/equilibrate them with ML. MM and ML/MM default to MM endpoint prep;
only ML/MM holds the reactive region during that prep. `md.preparation: input` accepts prepared
endpoints for any mode.

```yaml
reactant: solvated.pdb
engine:
  mode: ml
  mlip: uma
  ml_model: uma-s-1p2
  charge: 0                 # complete-system integer charge
  spin: 1                   # spin multiplicity
  ensemble: nvt
  timestep_fs: 0.5
```

```bash
fescape md -c md.yaml -w md_run --steps 10000 --minimize
```

`md` accepts omitted product/CVs and writes a trajectory, final restart and model provenance.
FES commands require endpoints and CVs. Coordinate outputs retain the original input atom order;
link-H virtual sites are internal to OpenMM.

## Interpreting barriers and transition states

A PMF maximum is a **candidate** at the specified CV projection and ensemble. Gradient alignment
with the string tangent is a path condition; it is not a transition-state test. SMwST reports
image-displacement convergence and perpendicular drift separately. All-rejected swarms cannot
establish convergence.

Committor shooting restores the candidate frame's positions and cell, removes CV bias, and
resamples velocities. Report pointwise probabilities and their uncertainty, censoring, and the
spread between configurations. Neither a pooled mean near 0.5 nor an interval containing 0.5
alone proves a transition-state ensemble.

The full-enzyme [eSEN-omol study by Gao et al.](https://arxiv.org/html/2609.09293v1) motivates
pure-ML periodic sampling and window-specific bias strengths. It uses umbrella/BayesWHAM and enhanced
sampling, without committor validation. FEScape retains decorrelation-aware MBAR and overlap checks.

## License

MIT. The OpenMM-ML backport retains its upstream license and [source provenance](https://github.com/t-0hmura/fescape/blob/master/src/fescape/_vendor/openmmml/PROVENANCE.md).
