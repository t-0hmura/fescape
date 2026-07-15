"""Pipeline orchestration (mdflow-style): an ordered list of idempotent stages, restart-safe, with
--from/--to selection and a status view. Each stage is skipped if its sentinel output already exists.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

STAGES: List[str] = ["minimize", "equilibrate", "release", "swarm"]


def _expected(workdir: Path, stage: str) -> List[Path]:
    from .stages.minimize import min_output
    from .stages.equilibrate import eq_output
    from .stages.release import release_output
    from .stages.swarm import swarm_output
    wd = Path(workdir)
    return {
        "minimize": [min_output(wd, "R"), min_output(wd, "P")],
        "equilibrate": [eq_output(wd, "R"), eq_output(wd, "P")],
        "release": [release_output(wd, "R"), release_output(wd, "P")],
        "swarm": [swarm_output(wd)],
    }[stage]


def _done(workdir: Path, stage: str) -> bool:
    return all(p.exists() for p in _expected(workdir, stage))


def status(workdir: Path) -> Dict[str, bool]:
    return {s: _done(workdir, s) for s in STAGES}


def _stage_index(stage: Optional[str], default: int) -> int:
    if stage is None:
        return default
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    return STAGES.index(stage)


def run_pipeline(cfg: dict, workdir: Path, from_stage: Optional[str] = None,
                 to_stage: Optional[str] = None, force: bool = False, do_fes: bool = True,
                 logger=print) -> Dict[str, bool]:
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    start = _stage_index(from_stage, 0)
    end = _stage_index(to_stage, len(STAGES) - 1)
    if start > end:
        raise ValueError(f"--from {from_stage!r} comes after --to {to_stage!r}")
    # An explicit --from means "redo from here": its outputs (and everything downstream) are stale, so
    # rerun them even if the sentinels exist. A bare run stays idempotent (resume, skipping done stages).
    force_from = force or (from_stage is not None)
    if force_from:
        # Rerunning [start, end] makes every stage from `start` to the LAST stage stale — including any
        # beyond `end` that a limited --to leaves untouched. Remove their sentinels so a later bare run
        # recomputes them instead of skipping on a now-inconsistent (old-generation) output.
        for j in range(start, len(STAGES)):
            for p in _expected(wd, STAGES[j]):
                if p.exists():
                    p.unlink()
    from .stages import minimize, equilibrate, release, swarm

    for i in range(start, end + 1):
        stage = STAGES[i]
        if not force_from and _done(wd, stage):
            logger(f"[skip] {stage} (outputs exist)")
            continue
        logger(f"=== {stage} ===")
        if stage == "minimize":
            for ep in ("R", "P"):
                minimize.run_minimize(cfg, ep, wd, logger)
        elif stage == "equilibrate":
            for ep in ("R", "P"):
                equilibrate.run_equilibrate(cfg, ep, wd, logger)
        elif stage == "release":
            for ep in ("R", "P"):
                release.run_release(cfg, ep, wd, logger)
        elif stage == "swarm":
            swarm.run_swarm(cfg, wd, do_fes=do_fes, logger=logger)
    return status(wd)


# --- shared MM-prep + the umbrella method (an alternative final FE step to the string method) ---------
MM_PREP: List[str] = ["minimize", "equilibrate", "release"]


def ensure_mm_prep(cfg: dict, workdir: Path, force: bool = False, logger=print) -> None:
    """Run minimize -> equilibrate -> release for both endpoints (idempotent unless ``force``)."""
    from .stages import minimize, equilibrate, release
    wd = Path(workdir)
    runners = {"minimize": minimize.run_minimize, "equilibrate": equilibrate.run_equilibrate,
               "release": release.run_release}
    for stage in MM_PREP:
        if not force and _done(wd, stage):
            logger(f"[skip] {stage} (outputs exist)")
            continue
        logger(f"=== {stage} ===")
        for ep in ("R", "P"):
            runners[stage](cfg, ep, wd, logger)


def run_umbrella_pipeline(cfg: dict, workdir: Path, force: bool = False, do_fes: bool = True,
                          logger=print) -> Dict[str, bool]:
    """`fescout umbrella`: MM-prep (shared) then PMF along the user's fixed reaction coordinate."""
    from .stages import umbrella
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    ensure_mm_prep(cfg, wd, force, logger)
    if not force and umbrella.umbrella_output(wd).exists():
        logger("[skip] umbrella (outputs exist)")
    else:
        logger("=== umbrella ===")
        umbrella.run_umbrella_method(cfg, wd, do_fes=do_fes, logger=logger)
    return {"umbrella": umbrella.umbrella_output(wd).exists()}
