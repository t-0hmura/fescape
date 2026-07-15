# FEScout

**F**ree **E**nergy **S**urface **C**alculation via string **O**ptimization, **U**mbrella sampling, and **T**S validation.

Automated **reaction free-energy pipeline**: given two **MD-ready** endpoint structures (reactant &
product — H added, periodic solvent box + AMBER topology already built by you), it runs MM
**minimize → equilibrate → restraint-release** and then an **ML/MM swarm-string** free-energy calculation
via the [`swarmfes`](https://github.com/t-0hmura/swarmfes) library, producing the reaction FES/PMF.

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

See `docs/DESIGN.md`. The MM prep delegates to OpenMM; the FES methods delegate to swarmfes
(SMwST + umbrella/MBAR).

> **Choosing `intermediates` / `reaction_path`.** The initial path follows your CV waypoints / intermediate
> structures *faithfully* (periodic-CV-aware). So `string` intermediates should be **sensible, low-energy**
> structures of the **same topology** (genuine reaction intermediates), and `umbrella` segments should trace
> a reasonable route in CV space — a high-energy or strained waypoint forces a strained initial path and the
> chained equilibration can diverge (you'll get a clear error naming the offending image). For a simple
> two-state reaction with no real intermediate, omit `intermediates` and let `string` build the direct path.

## Install

fescout runs in a swarmfes conda env (it depends on swarmfes + OpenMM). Create the swarmfes env
(`environment.yml` for MACE, `environment-uma.yml` for UMA — see the swarmfes repo), then:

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

fescout status -c system.yaml     # per-stage completion (MM prep + string)
fescout run -c system.yaml        # alias of `string` (idempotent; resume with --from/--to)
```

## License

MIT.
