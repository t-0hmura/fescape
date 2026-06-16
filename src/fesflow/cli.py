"""fesflow CLI: drive the MD-ready-endpoints -> ML/MM swarm-string reaction-FES pipeline."""
from __future__ import annotations

from pathlib import Path

import click

from . import __version__

TEMPLATE = """\
# fesflow pipeline config. Inputs must be MD-ready (H added, periodic box + AMBER parm built by you).
topology: system.prmtop
reactant: reactant.rst7        # MD-ready reactant coordinates (same topology as product)
product:  product.rst7         # MD-ready product coordinates

ml_region: [ ]                 # 0-based atom indices of the reactive region (the ML/QM-equivalent atoms)
restraint_force_k: 60.0        # swarm CV restraint (kcal/mol per CV-unit^2)
cvs:                           # swarmfes collective variables
  - {kind: distance, atoms: [[0, 1]], name: cv0}
  - {kind: distance, atoms: [[2, 3]], name: cv1}

md:                            # MM endpoint prep (OpenMM, full PME box, nothing frozen)
  minimize:    {steps: 5000}
  equilibrate: {nvt_ps: 50, restraint_weights: [10,10,5,2,1,0.5,0.2,0.1], per_stage_ps: 25}
  release:     {ps: 200}

engine: {mlip: mace, ml_model: mace-off23-small, precision: fp64, platform: auto, temperature_K: 300}
smwst:  {n_images: 16, n_iterations: 60}
swarm:  {n_swarm: 20, swarm_steps: 20, equil_steps: 2000}
fes:    {window_force: 60, window_steps: 200000, n_bins_s: 50}
"""


@click.group()
@click.version_option(__version__, message="fesflow %(version)s")
def main() -> None:
    """fesflow — automated reaction free-energy pipeline (MM prep -> ML/MM swarm-string FES)."""


@main.command()
def version() -> None:
    click.echo(f"fesflow {__version__}")


@main.command()
@click.option("-o", "--out", default="system.yaml", show_default=True)
def init(out: str) -> None:
    """Write a template system.yaml."""
    Path(out).write_text(TEMPLATE)
    click.echo(f"wrote template -> {out}")


def _drive(config: str, workdir, frm, to, force, do_fes):
    from .config import load_config
    from .pipeline import run_pipeline
    cfg = load_config(config)
    wd = workdir or cfg["_root"]
    st = run_pipeline(cfg, wd, from_stage=frm, to_stage=to, force=force, do_fes=do_fes, logger=click.echo)
    click.echo(f"[fesflow] status: {st}")


@main.command()
@click.option("-c", "--config", "config", required=True)
@click.option("-w", "--workdir", default=None)
@click.option("--from", "frm", default=None, help="start stage (minimize/equilibrate/release/swarm)")
@click.option("--to", "to", default=None, help="end stage")
@click.option("--force", is_flag=True, help="rerun stages even if outputs exist")
@click.option("--fes/--no-fes", "do_fes", default=True, help="run umbrella+MBAR FES after SMwST")
def run(config, workdir, frm, to, force, do_fes) -> None:
    """Run the pipeline (idempotent; resumable with --from/--to)."""
    _drive(config, workdir, frm, to, force, do_fes)


@main.command()
@click.option("-c", "--config", "config", required=True)
@click.option("-w", "--workdir", default=None)
def status(config, workdir) -> None:
    """Show per-stage completion."""
    from .config import load_config
    from .pipeline import status as _status
    cfg = load_config(config)
    for stage, done in _status(Path(workdir or cfg["_root"])).items():
        click.echo(f"  {'[x]' if done else '[ ]'} {stage}")


# per-stage subcommands (each runs just that stage)
for _stage in ("minimize", "equilibrate", "release", "swarm"):
    def _make(stage):
        @click.option("-c", "--config", "config", required=True)
        @click.option("-w", "--workdir", default=None)
        @click.option("--force", is_flag=True)
        def _cmd(config, workdir, force):
            _drive(config, workdir, stage, stage, force, True)
        _cmd.__name__ = stage
        _cmd.__doc__ = f"Run only the {stage} stage."
        return _cmd
    main.command(name=_stage)(_make(_stage))


if __name__ == "__main__":
    main()
