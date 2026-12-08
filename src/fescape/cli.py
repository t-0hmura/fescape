"""fescape CLI: drive the MD-ready-endpoints -> ML/MM swarm-string reaction-FES pipeline."""
from __future__ import annotations

from pathlib import Path
from functools import wraps

import click

from . import __version__

TEMPLATE = """\
# fescape pipeline config. Inputs must be MD-ready (H added, periodic box + AMBER parm built by you).
topology: system.prmtop
reactant: reactant.rst7        # MD-ready reactant coordinates (same topology as product)
product:  product.rst7         # MD-ready product coordinates

ml_region: [ ]                 # reactive region: 0-based atom indices, or {amber_mask: ":LIG"}, or
                               # {residues: [N, ...]} (resolved via ParmEd against the topology)
restraint_force_k: 60.0        # string/swarm + seed-preparation restraint (kcal/mol per CV-unit^2)
cvs:                           # fescape collective variables
  - {kind: distance, atoms: [[0, 1]], name: cv0}
  - {kind: distance, atoms: [[2, 3]], name: cv1}

md:                            # MM endpoint prep; reactive-region hold applies only to ML/MM
  minimize:    {steps: 5000}
  equilibrate: {nvt_ps: 50, restraint_weights: [10,10,5,2,1,0.5,0.2,0.1], per_stage_ps: 25}
  release:     {ps: 200}
  freeze_ml_region: true       # freeze the reactive (ml_region) geometry through MM prep (only solvent relaxes)
  # restraints: [{atoms: [10, 25], k: 20.0}]   # optional: also pin a forming/breaking bond during MM prep

# engine.charge/spin = the ML region's TOTAL charge & multiplicity (e.g. chorismate PRE = -2, SAM = +1).
# backends (all OMol25-domain, so charged active sites are in-domain — unlike neutral-organic MACE-OFF):
#   mlip: uma   ml_model: uma-s-1p2               (fairchem; default; fp32; needs a HuggingFace token)
#   mlip: mace  ml_model: MACE-OMOL-0             (mace-torch; fp32 MD)
#   mlip: orb   ml_model: orb_v3_conservative_omol (orb-models; fp32)
#   mlip: mm                                       (pure MM, NO ML — huge-system / conformational FES along
#                                                    the CVs; cannot make or break a bond; ml_region optional)
# precision (MLIP model): auto = fp32 (all backends; MD default, ~1.6-2.3x faster than fp64, no Hessian
#   here) | fp32 | fp64. fp64 is the higher-accuracy opt-in; keep md_precision auto either way.
# md_precision (OpenMM platform): auto = double for ML/MM, mixed for mm | double | mixed | single
engine: {mode: mlmm, method: oniom, link_mode: fixed, ensemble: nvt, mlip: uma, ml_model: uma-s-1p2, precision: auto, mlip_compile: false, md_precision: auto, platform: auto, timestep_fs: 0.5, temperature_K: 300, charge: 0, spin: 1}
smwst:  {n_images: 16, n_iterations: 60}            # `string` method only
swarm:  {n_swarm: 20, swarm_steps: 20, equil_steps: 2000, initialize_method: steered_md, steer_steps: 2000, steer_stages: 20, seed_check_stride: 50, seed_max_spacing_fraction: 0.5}
fes:    {window_force: 60, window_steps: 200000, n_bins_s: 50, sample_stride: 10, record_stride: 10, energy_stride: 0, decorrelate: true, min_effective_samples: 50, min_neighbor_overlap: 0.03, require_internal_maximum: true}

# `string` (optional): seed the initial path with intermediate structures (same topology), R -> I... -> P
# intermediates: [int1.rst7]

# `umbrella` (fixed reaction coordinate, CV space). single segment = concerted, several = multi-step:
# reaction_path:
#   segments:
#     - {from_cv: [1.43, 3.30], to_cv: [2.80, 1.54], n_windows: 16}

# Preview: fescape ts -c system.yaml -w run --dry-run
# Run:     fescape ts -c system.yaml -w run
# Uses stationary window recordings; completed configurations resume automatically.
# committor:
#   source: umbrella          # umbrella or string; auto is valid when only one method is present
#   basin_R: {cv: cv0, op: '<', val: 1.8}
#   basin_P: {cv: cv0, op: '>', val: 2.5}
#   n_shot_points: 50          # distinct recorded starting structures, with MBAR weights
#   n_shots: 100
#   max_time_ps: 5             # maximum per shot; stops at the first detected R/P entry
"""


@click.group()
@click.version_option(__version__, message="FEScape %(version)s")
def main() -> None:
    """FEScape — molecular dynamics and reaction free-energy sampling.

    MM, ML, ML/MM, QM-only or QM/MM dynamics and reaction free energies from prepared structures.
    """


@main.command()
def version() -> None:
    """Print the installed fescape version."""
    click.echo(f"fescape {__version__}")


def _user_errors(command):
    """Present configuration, file and calculation failures as CLI errors."""
    @wraps(command)
    def wrapped(*args, **kwargs):
        try:
            return command(*args, **kwargs)
        except (ValueError, RuntimeError, FileNotFoundError) as exc:
            raise click.ClickException(str(exc)) from exc
    return wrapped


@main.command()
@click.option("-c", "--config", required=True)
@click.option("-w", "--workdir", default=None, help="output directory (default: <config dir>/md)")
@click.option("--steps", type=click.IntRange(min=1), required=True)
@click.option("--record-stride", type=click.IntRange(min=1), default=100)
@click.option("--seed", type=click.IntRange(min=1), default=20260915)
@click.option("--minimize", is_flag=True, help="minimize with the selected Hamiltonian before MD")
@_user_errors
def md(config, workdir, steps, record_stride, seed, minimize):
    """Unbiased MM, ML, ML/MM, QM-only or QM/MM dynamics; product and CVs are optional."""
    from .config import load_config
    from .md import run_md
    cfg = load_config(config, require_product=False)
    wd = workdir or str(Path(cfg["_root"]) / "md")
    run_md(cfg, wd, steps=steps,
           record_stride=record_stride, seed=seed, minimize=minimize, logger=click.echo)


@main.command()
@click.option("-o", "--out", default="system.yaml", show_default=True)
@click.option("--force", is_flag=True, help="overwrite an existing file")
def init(out: str, force: bool) -> None:
    """Write a template system.yaml."""
    if Path(out).exists() and not force:
        raise click.ClickException(f"{out} already exists; pass --force to overwrite")
    from .render import atomic_write_text
    atomic_write_text(out, TEMPLATE)
    click.echo(f"wrote template -> {out}")


def _drive(config: str, workdir, frm, to, force, do_fes):
    from .config import load_config
    from .pipeline import run_pipeline
    cfg = load_config(config)
    wd = workdir or cfg["_root"]
    try:
        st = run_pipeline(cfg, wd, from_stage=frm, to_stage=to, force=force, do_fes=do_fes,
                          logger=click.echo)
    except ValueError as exc:                       # bad --from/--to stage name or order
        raise click.ClickException(str(exc))
    click.echo(f"[fescape] status: {st}")


@main.command()
@click.option("-c", "--config", "config", required=True)
@click.option("-w", "--workdir", default=None)
@click.option("--from", "frm", default=None, help="start stage (minimize/equilibrate/release/string)")
@click.option("--to", "to", default=None, help="end stage")
@click.option("--force", is_flag=True, help="rerun stages even if outputs exist")
@click.option("--fes/--no-fes", "do_fes", default=True, help="run umbrella+MBAR FES after SMwST")
@_user_errors
def run(config, workdir, frm, to, force, do_fes) -> None:
    """Run the string-method pipeline: MM prep -> SMwST -> umbrella/MBAR along the optimized path (same as `string`).

    `umbrella` (fixed path) and `ts` (committor) are separate commands.
    Resumable with --from/--to.
    """
    _drive(config, workdir, frm, to, force, do_fes)


@main.command()
@click.option("-c", "--config", "config", required=True)
@click.option("-w", "--workdir", default=None)
@click.option("--from", "frm", default=None, help="start stage (minimize/equilibrate/release/string)")
@click.option("--to", "to", default=None, help="end stage")
@click.option("--force", is_flag=True, help="rerun stages even if outputs exist")
@click.option("--fes/--no-fes", "do_fes", default=True, help="run umbrella+MBAR FES after SMwST")
@click.option("--phase", type=click.Choice(["full", "prepare", "window", "collect"]),
              default="full", show_default=True,
              help="split path preparation, one array window, and collect")
@click.option("--window", type=int, default=None, help="zero-based window index for --phase window")
@_user_errors
def string(config, workdir, frm, to, force, do_fes, phase, window) -> None:
    """String-method (SMwST) reaction FES: MM prep -> optimize the path -> umbrella/MBAR -> TS."""
    if phase == "full":
        if window is not None:
            raise click.ClickException("--window is valid only with --phase window")
        _drive(config, workdir, frm, to, force, do_fes)
        return
    if frm is not None or to is not None:
        raise click.ClickException("--from/--to are valid only with --phase full")
    from .config import load_config
    from .pipeline import run_string_pipeline
    cfg = load_config(config)
    wd = workdir or cfg["_root"]
    st = run_string_pipeline(
        cfg, wd, force=force, do_fes=do_fes, phase=phase, window=window, logger=click.echo)
    click.echo(f"[fescape] string status: {st}")


@main.command()
@click.option("-c", "--config", "config", required=True)
@click.option("-w", "--workdir", default=None)
@click.option("--force", is_flag=True, help="rerun even if outputs exist")
@click.option("--fes/--no-fes", "do_fes", default=True, help="run umbrella+MBAR FES")
@click.option("--phase", type=click.Choice(["full", "prepare", "window", "collect"]),
              default="full", show_default=True,
              help="split prepare, one array window, and collect; full preserves the existing workflow")
@click.option("--window", type=int, default=None, help="zero-based window index for --phase window")
@_user_errors
def umbrella(config, workdir, force, do_fes, phase, window) -> None:
    """Umbrella sampling along your fixed reaction coordinate: MM prep -> umbrella/MBAR -> TS.

    Define the path in `reaction_path` (CV-space segments; single = concerted, multiple = multi-step)."""
    from .config import load_config
    from .pipeline import run_umbrella_pipeline
    cfg = load_config(config)
    wd = workdir or cfg["_root"]
    st = run_umbrella_pipeline(cfg, wd, force=force, do_fes=do_fes, phase=phase,
                               window=window, logger=click.echo)
    click.echo(f"[fescape] umbrella status: {st}")


@main.command()
@click.option("-c", "--config", "config", required=True)
@click.option("-w", "--workdir", default=None)
@click.option("--method", type=click.Choice(["umbrella", "string"]), default=None,
              help="which FES supplied the candidates (required if both are present)")
@click.option("--dry-run", is_flag=True, help="select structures and show the shooting budget without MD")
@_user_errors
def ts(config, workdir, method, dry_run) -> None:
    """Assess candidate TS ensembles with unbiased committor shooting.

    Uses stationary umbrella recordings from either method; resumes completed configurations.
    Define committor.basin_R/basin_P, or one adjacent basin pair per reaction step."""
    from .config import load_config
    from .stages.ts import run_committor_stage
    cfg = load_config(config)
    if method:
        cfg["committor"]["source"] = method
    wd = workdir or cfg["_root"]
    try:
        out = run_committor_stage(cfg, wd, logger=click.echo, dry_run=dry_run)
    except (ValueError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"[fescape] committor -> {out}")


main.add_command(ts, name="committor")


@main.command()
@click.option("-c", "--config", "config", required=True)
@click.option("-w", "--workdir", default=None)
@_user_errors
def status(config, workdir) -> None:
    """Show per-stage completion (MM prep + whichever FES method(s) + committor have run).

    A stage shows complete only if its outputs exist AND their fingerprint still matches the current
    config/inputs — so a stale (config-changed or upstream-rerun) stage reads as pending."""
    from .config import load_config
    from .pipeline import status as _status, _done
    cfg = load_config(config)
    wd = Path(workdir or cfg["_root"])
    rows = _status(wd, cfg)
    # `swarm` is the internal registry name for the `string` method; show it as such, then the
    # alternative `umbrella` method and the `committor` validation (each independent of the string path).
    label = {"swarm": "string (swarm)"}
    for stage, done in rows.items():
        click.echo(f"  {'[x]' if done else '[ ]'} {label.get(stage, stage)}")
    click.echo(f"  {'[x]' if _done(wd, 'umbrella', cfg) else '[ ]'} umbrella")
    click.echo(f"  {'[x]' if _done(wd, 'committor', cfg) else '[ ]'} committor")


# per-stage subcommands (each runs just that stage; idempotent unless --force)
for _stage in ("minimize", "equilibrate", "release", "swarm"):
    def _make(stage):
        @click.option("-c", "--config", "config", required=True)
        @click.option("-w", "--workdir", default=None)
        @click.option("--force", is_flag=True, help="rerun even if up to date")
        @_user_errors
        def _cmd(config, workdir, force):
            from .config import load_config
            from .pipeline import run_single_stage
            cfg = load_config(config)
            wd = workdir or cfg["_root"]
            st = run_single_stage(cfg, wd, stage, force=force, logger=click.echo)
            click.echo(f"[fescape] status: {st}")
        _cmd.__name__ = stage
        _cmd.__doc__ = f"Run only the {stage} stage (idempotent unless --force)."
        return _cmd
    main.command(name=_stage)(_make(_stage))


if __name__ == "__main__":
    main()
