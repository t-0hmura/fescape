# fesflow

Automated **reaction free-energy pipeline**: given two **MD-ready** endpoint structures (reactant &
product — H added, periodic solvent box + AMBER topology already built by you), it runs MM
**minimize → equilibrate → restraint-release** and then an **ML/MM swarm-string** free-energy calculation
via the [`swarmfes`](https://github.com/t-0hmura/swarmfes) library, producing the reaction FES/PMF.

Everything runs in the full periodic solvent box with PME; nothing is frozen (equilibration uses harmonic
positional *restraints*, released before the production/ML/MM stages). The stage-orchestration design
(idempotent, restartable, `--from/--to`, `status`, one YAML) is adapted from `mdflow`.

## Pipeline

`minimize → equilibrate → release → swarm` (see `docs/DESIGN.md`). The first three are MM (OpenMM); the
last delegates to swarmfes (SMwST + umbrella/MBAR FES).

## Install

fesflow runs in a swarmfes conda env (it depends on swarmfes + OpenMM). Create the swarmfes env
(`environment.yml` for MACE, `environment-uma.yml` for UMA — see the swarmfes repo), then:

```bash
pip install git+https://github.com/t-0hmura/fesflow.git
# or, in a clone:  pip install -e .
```

## Usage

```bash
fesflow init -o system.yaml      # write a template config
# edit system.yaml: topology/reactant/product, ml_region, cvs, md/engine/smwst/swarm/fes
fesflow run -c system.yaml       # full pipeline (idempotent; resume with --from/--to)
fesflow status -c system.yaml    # per-stage completion
fesflow swarm -c system.yaml     # run only the ML/MM swarm-string stage
```

## License

MIT.
