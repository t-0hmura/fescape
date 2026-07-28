# FEScout — design

An automated pipeline that takes **two MD-ready endpoint structures** (reactant & product) and produces a
**reaction free-energy surface / PMF** via ML/MM swarm-string MD. It builds on its own SMwST + FES engine
(CV, string, swarm-of-trajectories, umbrella/MBAR) driving an OpenMM ML/MM backend.

## Input contract (the user's preprocessing)

Two structures that differ only in coordinates, both already **MD-ready**: H-added, in a **periodic
solvent box**, with an AMBER topology (`prmtop`) built. Preprocessing (protonation, box, parameters,
ligand FF) is the **user's responsibility** — fescout does not build boxes or parameterize ligands.

Typically: one shared `prmtop` + two coordinate files (`reactant.rst7`, `product.rst7`), since the two
end points share atoms and topology.

## Pipeline (mdflow-style stages)

A flat ordered list of idempotent stages (mirroring mdflow's `pipeline.py` design: skip if the sentinel
output exists, `--from/--to`, `status`, restart-safe). **Everything runs in the full periodic solvent box
with PME.** During MM prep the reactive (ML) region is frozen (mass 0) by default
(`md.freeze_ml_region`) so only the solvent relaxes; the FES production never freezes anything.

```
MM_PREP = ["minimize", "equilibrate", "release"]   # shared, idempotent
#   minimize     a_min/{R,P}/min.rst7        MM energy minimization (OpenMM, PME, full box)
#   equilibrate  b_eq/{R,P}/eq.rst7          NVT->NPT with DESCENDING positional restraints on the solute
#   release      c_release/{R,P}/rel.rst7    restraint-release MD -> relaxed MM-equilibrated end points
```

The MM prep (pure OpenMM, no ML) is shared by three reaction free-energy **methods**, selected by command:

```
fescout string   -> d_swarm/      SMwST optimizes the path, then umbrella/MBAR (built in). Optional
                                   `intermediates:` give an initial path through several structures.
fescout umbrella -> d_umbrella/    umbrella/MBAR along a USER-FIXED reaction coordinate (reaction_path,
                                   CV space). single segment = concerted, several = multi-step. No SMwST.
fescout ts       -> d_committor/   committor (pB): shoot unbiased trajectories from the extracted TS,
                                   classify into the R/P basins. n_shot_points>1 -> committor distribution.
```

- `string`/`umbrella` sample MBAR CVs at `sample_stride`, record structures at `record_stride`, and record
  energy only at an explicit `energy_stride` (the built-in `TrajectoryRecorder` -> AMBER NetCDF + npz).
- Split umbrella jobs bind preparation to seed/path inputs and bind each window marker separately to its
  resolved force/equilibration/steps/strides. Analysis-only changes reuse all samples; a
  `window_steps_by_index` change makes only the named window stale.
  They extract the TS structure(s) at the PMF
  barrier(s) (`tsextract`, one `ts_k.rst7` per barrier for multi-step). `ts` reads those + shoots.
- The FES tail (record -> umbrella/MBAR -> TS extraction) is shared by `string` and `umbrella` in
  `fe_core.run_production_fes`; they differ only in how the window string is produced (SMwST vs fixed RC).

## Reuse of mdflow's design (copied, not imported)

mdflow is AMBER-`pmemd`-based with a raw-PDB→build-box input contract — the opposite engine and contract,
so nothing is imported. What is reused as a *pattern*: the STAGES list + idempotent `run_pipeline` +
`_expected_outputs` + `status`; the `defaults.py`-single-source + deep-merge `config.py`; the Click
CLI with per-stage subcommands + `run`/`status`/`init`; `render.atomic_write_text`; the restart-resume
pattern. (An HPC `submit`/`sites` renderer is a possible future addition, not currently implemented.)

## Config (`system.yaml`)

```yaml
topology: system.prmtop
reactant: reactant.rst7
product:  product.rst7
ml_region: [ ... ]          # 0-based indices of the reactive region
cvs: [ ... ]                # CV specs (distance / distance_difference / torsion)
restraint_force_k: 60.0     # string/swarm and seed-preparation CV restraint
md:
  minimize:    {steps: 5000}
  equilibrate: {restraint_weights: [10,10,5,2,1,0.5,0.2,0.1], per_stage_ps: 25, nvt_ps: 50}
  release:     {ps: 200}    # restraint-free MD to relax
engine: {mlip: mace, method: oniom, embedding: mechanical, ml_model: MACE-OMOL-0, charge: -2, spin: 1, precision: auto, mlip_compile: false, md_precision: auto, platform: auto, temperature_K: 300}
smwst: {n_images: 16, n_iterations: 60}      # string method only
swarm: {n_swarm: 20, swarm_steps: 20, equil_steps: 2000,
        initialize_method: steered_md, steer_steps: 2000, steer_stages: 20,
        seed_check_stride: 50, seed_max_spacing_fraction: 0.5}
fes:   {window_force: 60, window_steps: 200000, n_bins_s: 50,
        sample_stride: 10, record_stride: 10, energy_stride: 0,
        decorrelate: true, min_effective_samples: 50,
        min_neighbor_overlap: 0.03, require_internal_maximum: true}

# string: optional initial path through intermediate structures (same topology)
intermediates: [int1.rst7]

# umbrella: fixed reaction coordinate in CV space (single segment = concerted, several = multi-step)
reaction_path:
  segments:
    - {from_cv: [1.43, 3.30], to_cv: [2.80, 1.54], n_windows: 16}

# ts: committor basins (CV-space predicates) + shooting parameters
committor:
  basin_R: {cv: cv0, op: '<', val: 1.8}
  basin_P: {cv: cv0, op: '>', val: 2.5}
  n_shots: 100
  n_shot_points: 1            # >1 -> committor distribution over near-barrier frames
```

`engine`/`smwst`/`swarm`/`fes` blocks configure the corresponding engine and sampling cores. fescout owns
`md.*` (the MM prep), `reaction_path`/`committor`/`intermediates`, and the orchestration.

## Backends (`fescout/backends.py`)

Every ML backend is built as an **energy+forces ASE calculator** and driven inside the periodic OpenMM box
through fescout's own per-step `openmm.PythonForce` (fescout.mlmm). The force gives the calculator an
isolated capped ML-region cluster, calls `get_potential_energy`/`get_forces`, and writes
`engine.charge`/`spin` onto `atoms.info`, which each model reads at evaluation time. The periodic MM
residual owns cell/image interactions. A backend therefore only needs energy + forces; the Hessian / freeze / pysis
machinery of `pdb2reaction`'s backends is a TS-path concern and is dropped here. `backends.py` mirrors
`pdb2reaction.backends` (independent repos — the duplication is intentional), reduced to that ASE calculator:

| `mlip` | library | default model | default `precision` |
|---|---|---|---|
| `mace` | mace-torch | `MACE-OMOL-0` (`mace_omol` extra_large) | fp32 |
| `uma`  | fairchem-core | `uma-s-1p2` | fp32 |
| `orb`  | orb-models | `orb_v3_conservative_omol` | fp32 |
| `mm`   | — (pure MM) | — | — |

The model families are the OMol25-domain foundation MLIPs, so a charged active site (−2 chorismate, +1 SAM)
is in domain — unlike neutral-organic MACE-OFF. Two decoupled precision axes:

- `precision` — MLIP **model** precision; `auto` = **fp32 for every backend** (fescout runs MD, not a
  finite-difference Hessian, so the fp64 that `pdb2reaction` uses for MACE/ORB is unnecessary here; fp32 is
  ~1.6-2.3x faster with negligible force error). `fp64` is an opt-in.
- `md_precision` — OpenMM **platform** precision; `auto` = `double` for ML/MM (mixed/single NaN the ML/MM MD),
  `mixed` for a pure `mm` run.

`mlip: mm` skips the ML potential entirely (no ML PythonForce is added), running the whole box at the
AMBER (MM) level — for a system too large for an ML region, or a purely conformational FES along the CVs.
The MM topology is fixed, so it cannot make or break a bond. `ml_region` is then optional.

### ML/MM engine (`fescout/mlmm.py`) — two methods (`engine.method`)

**`method: oniom` (subtractive, DEFAULT).** Its literal definition is
`E = E_MM(real,PBC) + E_ML(model+link-H,vacuum) − E_MM(model real atoms,NoCutoff)`. Evaluating the two MM
forces separately is numerically unsafe on GPU: an individually singular force can overflow OpenMM's
fixed-point force buffer before the final sum cancels it. Production therefore performs the subtraction
**symbolically while constructing the System**. `carve_mm_system` deletes model-internal bonded terms and
adds zero ML–ML primary-image exceptions; `build_ml_force` then adds the vacuum capped-model ML energy.
The literal implementation remains Reference-only as a test/debug oracle. NoCutoff and PME regression tests
compare the two forms directly and require the total energy and every atomic force to agree.

**`method: qmmm` (additive).** `E = E_ML(model,vacuum) + E_MM(environment) + E_ML-MM`. With fixed Amber
charges (mechanical embedding), this is algebraically the same Hamiltonian as the symbolically simplified
ONIOM expression above, so both method names intentionally use the same bounded System construction. Every
ML–ML primary-image pair is excluded by a topology-fixed pair set; periodic exceptions preserve the
`MM(real,PBC) − MM(model,NoCutoff)` residual, including ML periodic-image interactions at MM level. Selecting
pairs once from the initial distance would not define a valid MD Hamiltonian.

`engine.embedding: mechanical` keeps ML↔MM electrostatics as fixed-charge MM terms and the MLIP sees only
the vacuum model. It is the only supported embedding mode and remains valid for link-H regions.

**Link-H at a cut bond.** When `ml_region` cuts a covalent bond (ML region = part of a residue, not a whole
molecule), each ML/MM boundary bond gets a **link-H** (the ML/MM link atom; "cap-H" is cluster-model
terminology) capping the ML frontier atom's dangling valence for the `E_ML` evaluation. Scaled placement
(Morokuma/Dapprich): `r_H = r_ML + g·(r_MM - r_ML)`, `g = (CR(ML)+CR(H)) / (CR(ML)+CR(MM))` (covalent
radii). `g` is geometry-independent, so `r_H` is **linear** in `(r_ML, r_MM)` and the link-H force splits
**exactly** back onto the two real atoms by the scaled Jacobian: `F_ML += (1-g)·F_H`, `F_MM += g·F_H` (net
force conserved). Each neutral link-H adds one electron, so `engine.charge`/`spin` describe the **capped**
subsystem (charge unchanged; an odd boundary-bond count flips the electron-count parity — the parity is
validated at build, with an actionable error). This has no openmm-ml equivalent (openmm-ml has no link
atoms), so it is validated by finite difference against the returned forces at the two frontier atoms.

**No virtual sites in the ML region.** An MLIP has no extra-point particle, so a virtual site (e.g. an OPC
water's EPW) cannot be represented by the ML model. The `{within}` selector
therefore never sweeps a **solvent-water** residue into the region — bulk pocket waters belong at MM level in
the periodic MM residual, and a specific catalytic water must be named explicitly — and `resolve_ml_atoms` rejects any
virtual site brought in by an explicit selector. So the model-MM set exactly matches the ML real-atom set
(the model-MM partial-charge sum stays non-integer under `exclude_backbone`, which is correct: the Cα-Cβ cut
splits a residue's charge, and the real/model MM terms use those same partials, so they still cancel).

`backends.py` keeps every torch/mace/fairchem/orb import inside the per-backend builder, so the module (and
the `resolve_*` logic the CPU tests cover) imports under the thin CI environment.

**Per-step cost.** Profiling the real ML/MM step (the per-step PythonForce + carve_mm_system, 24-atom ML region in
a 9651-atom PME box, OpenCL) shows the **MLIP forward dominates (~90–95 % of the step); the PythonForce
bridge + MM box is only ~5–9 %** — so bridge micro-optimization is not worthwhile, and the lever is the
model dtype. **fp32 vs fp64**: MACE-OMOL 71→43 ms/step (~1.6×), ORB 52→22 ms/step (~2.3×); UMA already fp32.
Since fescout runs no finite-difference Hessian, **fp32 is the default** (`precision: auto`), with `md_precision`
staying double; `precision: fp64` is the opt-in. cuequivariance can accelerate MACE's e3nn tensor products but its benefit on a
small (24-atom) fp64 region is uncertain (small graphs can even regress), so it is not enabled by default.
There is no faster charge-aware route: the native openmm-torch TorchForce MACE path does not pass charge/spin,
so a charged active site requires the per-step PythonForce bridge.

## Status

Implemented + validated on alanine (CPU): MM prep (minimize/equilibrate/release) + three reaction-FES
methods (`string`, `umbrella`, `ts`) with per-step recording and TS extraction. umbrella PMF + TS
extraction + committor (single pB and distribution) verified end to end.

Backends validated on GPU (solvated chorismate-mutase active site, ML region = PRE, charge -2):
**MACE-OMOL, UMA (uma-s-1p2) and ORB (orb_v3_conservative_omol) each run the full CM pipeline end to end**
(MM prep -> umbrella PMF -> TS -> committor), with the ML-region charge confirmed reaching each model
(energy at charge 0 vs -2 differs). The ML/MM bridge and the pure-`mm` mode were also exercised on the
larger solvated BezA system (57205 atoms, SAM+GPP ML region). Each backend has its own conda env (MACE /
UMA / ORB dependency stacks are mutually incompatible).
