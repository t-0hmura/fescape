# FEScout

**F**ree **E**nergy **S**urface **C**alculation via string **O**ptimization, **U**mbrella sampling, and **T**S validation.

Automated **reaction free-energy pipeline**: given two **MD-ready** endpoint structures (reactant &
product — H added, periodic solvent box + AMBER topology already built by you), it runs MM
**minimize → equilibrate → restraint-release** and then an **ML/MM swarm-string** free-energy calculation
via its built-in swarm-string / FES engine, producing the reaction FES/PMF.

Everything runs in the full periodic solvent box with PME; nothing is frozen (equilibration uses harmonic
positional *restraints*, released before the production/ML/MM stages). The stage-orchestration design
(idempotent, restartable, `--from/--to`, `status`, one YAML) is adapted from `mdflow`.

## Pipeline

Shared **MM endpoint prep** `minimize → equilibrate → release` (OpenMM, full PME box), then one of three
reaction free-energy methods. `string` and `umbrella` record energy + structure every `record_stride`
production steps and extract the TS structure(s) at the PMF barrier; `ts` validates them by committor.

| command | what it does |
|---|---|
| `fescout string`   | SMwST optimizes the path, then umbrella/MBAR → PMF + TS. Optional `intermediates:` give an initial path through several structures (multi-step). |
| `fescout umbrella`  | PMF along a **fixed** reaction coordinate you define in CV space (`reaction_path.segments`; one segment = concerted, several = multi-step). No path optimization. |
| `fescout ts`        | **Committor (pB)** validation of the extracted TS: shoot unbiased trajectories, classify into the R/P basins (`committor.basin_R/basin_P`); `n_shot_points>1` gives the committor distribution. |

See `docs/DESIGN.md`. The MM prep and the FES methods both run on OpenMM, with the SMwST / umbrella-MBAR /
committor engine built in (no external dependency).

> **Choosing `intermediates` / `reaction_path`.** The initial path follows your CV waypoints / intermediate
> structures *faithfully* (periodic-CV-aware). So `string` intermediates should be **sensible, low-energy**
> structures of the **same topology** (genuine reaction intermediates), and `umbrella` segments should trace
> a reasonable route in CV space — a high-energy or strained waypoint forces a strained initial path and the
> chained equilibration can diverge (you'll get a clear error naming the offending image). For a simple
> two-state reaction with no real intermediate, omit `intermediates` and let `string` build the direct path.

## From a PDB (system prep — the user's responsibility)

fescout starts from an **MD-ready** system; building it is upstream (fescout does **not** build boxes or
parameterize). The typical route from a raw PDB:

1. **Parameterize + solvate** the reactant complex (e.g. with AmberTools `tleap`, or the `mdflow a_top`
   helper): protein FF (ff14SB) + ligand FF (GAFF2 from an antechamber `mol2` + `frcmod`), a periodic
   water box, and neutralizing ions → one `complex.parm7` + `reactant.rst7`.
2. **Make the product endpoint on the *same* topology**: generate the product geometry (same atoms,
   reacted coordinates) as `product.rst7` — e.g. remap the product structure onto the solvated box,
   keeping the water/ions and swapping only the solute coordinates. **R and P must share `complex.parm7`.**
3. **Pick the reaction coordinate**: the CV atom pairs whose distance changes most between R and P (a
   forming bond shrinks, a breaking bond grows) and the ML region (the reactive atoms treated by the MLIP).

Then hand `complex.parm7`, `reactant.rst7`, `product.rst7` to fescout.

## Install

fescout runs in a conda env carrying OpenMM + a MACE/UMA backend. Create it
(`environment.yml` for MACE, `environment-uma.yml` for UMA), then:

```bash
pip install git+https://github.com/t-0hmura/fescout.git
# or, in a clone:  pip install -e .
```

## Usage

```bash
fescout init -o system.yaml       # write a template config (shows reaction_path / committor blocks)
# edit system.yaml: topology/reactant/product, ml_region, cvs, md/engine/...

fescout string   -c system.yaml   # MM prep -> SMwST -> umbrella/MBAR -> PMF + TS
fescout umbrella -c system.yaml   # MM prep -> umbrella along your fixed reaction coordinate -> PMF + TS
fescout ts       -c system.yaml   # committor (pB) validation of the TS from string/umbrella

fescout status -c system.yaml     # per-stage completion (fingerprint-aware: stale stages read pending)
fescout run -c system.yaml        # full pipeline (idempotent; resume with --from/--to string/...)
```

All commands are **restart-safe** and **idempotent**: a stage is re-run only if its output is missing or
its fingerprint (the config that affects it + its inputs + its upstream stage) changed. So editing
`fes.window_steps`, a CV, an endpoint, or the topology automatically invalidates that stage and everything
downstream — including the other FES method and the committor, which share the MM prep. Per-stage commands
(`fescout minimize/equilibrate/release/swarm`) run one stage each and are idempotent unless `--force`.

### Config (`system.yaml`)

| key | meaning |
|---|---|
| `topology` / `reactant` / `product` | MD-ready `parm7` + the two endpoint `rst7` (same topology) |
| `ml_region` | 0-based atom indices of the reactive region (treated by the MLIP) |
| `cvs` | collective variables (`distance` / `distance_difference` / `torsion`) |
| `restraint_force_k` | CV restraint force constant (kcal/mol per CV-unit²) |
| `md.*` | MM prep — `minimize` / `equilibrate` (NVT→NPT descending restraints) / `release` |
| `md.freeze_ml_region` | freeze the reactive region (mass 0) through **all** of MM prep so only the solvent relaxes (default `true`); pure-MM prep would otherwise collapse a not-yet-formed bond to the MM equilibrium length. `false` uses a soft `md.ml_restraint_k` restraint instead |
| `md.restraints` | optional distance restraints during MM prep — `[{atoms: [i,j], k, r0?}]`; `r0` defaults to each endpoint's own input distance |
| `engine` | `mlip: mace\|uma`, `ml_model`, `precision` (fp64 recommended), `platform`, `temperature_K` |
| `smwst` / `swarm` / `fes` | string-method / swarm / umbrella-MBAR sampling parameters |
| `reaction_path.segments` | `umbrella`: fixed CV-space path (`from_cv`/`to_cv`/`n_windows`) |
| `intermediates` | `string`: optional initial-path structures (same topology) |
| `committor.basin_R/basin_P` | `ts`: CV-space basin predicates + `n_shots` / `n_shot_points` / `max_steps` |

The `engine`/`smwst`/`swarm`/`fes` blocks are the engine's own parameters; `md.*`, `reaction_path`,
`committor`, `intermediates` are fescout's. The MBAR analysis temperature follows `engine.temperature_K`.

## License

MIT.
