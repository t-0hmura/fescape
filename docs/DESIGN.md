# fesflow — design

An automated pipeline that takes **two MD-ready endpoint structures** (reactant & product) and produces a
**reaction free-energy surface / PMF** via ML/MM swarm-string MD. It is the application layer over the
[`swarmfes`](https://github.com/t-0hmura/swarmfes) library (which provides the SMwST + FES method).

## Input contract (the user's preprocessing)

Two structures that differ only in coordinates, both already **MD-ready**: H-added, in a **periodic
solvent box**, with an AMBER topology (`prmtop`) built. Preprocessing (protonation, box, parameters,
ligand FF) is the **user's responsibility** — fesflow does not build boxes or parameterize ligands.

Typically: one shared `prmtop` + two coordinate files (`reactant.rst7`, `product.rst7`), since the two
end points share atoms and topology.

## Pipeline (mdflow-style stages)

A flat ordered list of idempotent stages (mirroring mdflow's `pipeline.py` design: skip if the sentinel
output exists, `--from/--to`, `status`, restart-safe). **Everything runs in the full periodic solvent box
with PME; nothing is ever frozen** (positional *restraints* during equilibration are fine — freezing is
not).

```
MM_PREP = ["minimize", "equilibrate", "release"]   # shared, idempotent
#   minimize     a_min/{R,P}/min.rst7        MM energy minimization (OpenMM, PME, full box)
#   equilibrate  b_eq/{R,P}/eq.rst7          NVT->NPT with DESCENDING positional restraints on the solute
#   release      c_release/{R,P}/rel.rst7    restraint-release MD -> relaxed MM-equilibrated end points
```

The MM prep (pure OpenMM, no ML) is shared by three reaction free-energy **methods**, selected by command:

```
fesflow string   -> d_swarm/      SMwST optimizes the path, then umbrella/MBAR (swarmfes). Optional
                                   `intermediates:` give an initial path through several structures.
fesflow umbrella -> d_umbrella/    umbrella/MBAR along a USER-FIXED reaction coordinate (reaction_path,
                                   CV space). single segment = concerted, several = multi-step. No SMwST.
fesflow ts       -> d_committor/   committor (pB): shoot unbiased trajectories from the extracted TS,
                                   classify into the R/P basins. n_shot_points>1 -> committor distribution.
```

- `string`/`umbrella` record energy + structure every `record_stride` production steps
  (`swarmfes.TrajectoryRecorder` -> AMBER NetCDF + npz) and extract the TS structure(s) at the PMF
  barrier(s) (`tsextract`, one `ts_k.rst7` per barrier for multi-step). `ts` reads those + shoots.
- The FES tail (record -> umbrella/MBAR -> TS extraction) is shared by `string` and `umbrella` in
  `fe_core.run_production_fes`; they differ only in how the window string is produced (SMwST vs fixed RC).

## Reuse of mdflow's design (copied, not imported)

mdflow is AMBER-`pmemd`-based with a raw-PDB→build-box input contract — the opposite engine and contract,
so nothing is imported. What is reused as a *pattern*: the STAGES list + idempotent `run_pipeline` +
`_expected_outputs` + `status`; the `defaults.py`-single-source + deep-merge `config.py`; the Click
`DefaultGroup` CLI with per-stage subcommands + `run`/`status`/`submit`/`init`; the `sites/` submit-script
renderer (PBS/UGE/local) with per-node preflight; `render.atomic_write`; the restart-resume pattern.

## Config (`system.yaml`)

```yaml
topology: system.prmtop
reactant: reactant.rst7
product:  product.rst7
ml_region: [ ... ]          # 0-based indices of the reactive region (swarmfes ml_region)
cvs: [ ... ]                # swarmfes CV specs (distance / distance_difference / torsion)
restraint_force_k: 60.0     # swarm CV restraint
md:
  minimize:    {steps: 5000}
  equilibrate: {restraint_weights: [10,10,5,2,1,0.5,0.2,0.1], per_stage_ps: 50, nvt_ps: 50}
  release:     {ps: 200}    # restraint-free MD to relax
engine: {mlip: mace, ml_model: mace-off23-small, precision: fp64, platform: auto, timestep_fs: 1.0, temperature_K: 300}
smwst: {n_images: 16, n_iterations: 60}      # string method only
swarm: {n_swarm: 20, swarm_steps: 20, equil_steps: 2000}
fes:   {window_force: 60, window_steps: 200000, n_bins_s: 50, record_stride: 10}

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
hpc:   {site: pbs, ...}
```

`engine`/`smwst`/`swarm`/`fes` blocks are passed straight to swarmfes. fesflow owns `md.*` (the MM prep),
`reaction_path`/`committor`/`intermediates`/`record_stride`, and the orchestration.

## Status

Implemented + validated on alanine (CPU): MM prep (minimize/equilibrate/release) + three reaction-FES
methods (`string`, `umbrella`, `ts`) with per-step recording and TS extraction. umbrella PMF + TS
extraction + committor (single pB and distribution) verified end to end. Independent private repo; depends
on swarmfes. Runs in the swarmfes conda env (MACE) or swarmfes-uma (UMA).
