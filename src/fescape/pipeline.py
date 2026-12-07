"""Pipeline orchestration (mdflow-style): an ordered list of restart-safe stages with --from/--to and a
status view. A stage is skipped only if its sentinel output exists AND a fingerprint manifest confirms the
config + inputs + upstream stage that produced it are unchanged. Changing a stage's config/inputs (or
rerunning an upstream stage) therefore invalidates it and everything downstream — including the other FES
method and the committor, which share the MM prep.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional

STAGES: List[str] = ["minimize", "equilibrate", "release", "swarm"]
MM_PREP: List[str] = ["minimize", "equilibrate", "release"]
_ALIAS = {"string": "swarm"}                     # `string` is the user-facing name for the `swarm` stage
_UPSTREAM = {"minimize": None, "equilibrate": "minimize", "release": "equilibrate",
             "swarm": "release", "umbrella": "release"}


def _expected(workdir: Path, stage: str) -> List[Path]:
    from .stages.minimize import min_output
    from .stages.equilibrate import eq_output
    from .stages.release import release_output
    from .stages.swarm import swarm_output
    from .stages.umbrella import umbrella_output
    from .stages.ts import committor_output
    wd = Path(workdir)
    return {
        "minimize": [min_output(wd, "R"), min_output(wd, "P")],
        "equilibrate": [eq_output(wd, "R"), eq_output(wd, "P")],
        "release": [release_output(wd, "R"), release_output(wd, "P")],
        "swarm": [swarm_output(wd)],
        "umbrella": [umbrella_output(wd)],
        "committor": [committor_output(wd)],
    }[stage]


# --- fingerprint manifest (config + inputs + upstream identity per stage) -----------------------------
def _manifest_file(workdir: Path) -> Path:
    return Path(workdir) / ".fescape" / "manifest.json"


def _load_manifest(workdir: Path) -> dict:
    p = _manifest_file(workdir)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text())
    except (json.JSONDecodeError, OSError):
        return {}


def _save_manifest(workdir: Path, man: dict) -> None:
    p = _manifest_file(workdir)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{p.name}.", suffix=".tmp", dir=p.parent)
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(man, fh, indent=2, sort_keys=True)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _sig(path):
    """Cheap content signature (size, mtime_ns) for an input file; None if absent."""
    if not path:
        return None
    try:
        st = os.stat(path)
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(json.loads(json.dumps(obj, default=str)), sort_keys=True).encode()).hexdigest()[:16]


def _engine_fingerprint(engine: dict) -> dict:
    """Return only engine settings that affect the selected Hamiltonian.

    Mechanical embedding is omitted, which preserves preparation generated before the key was surfaced;
    electrostatic embedding and the resolved gpu4pyscf options enter the fingerprint.
    """
    out = dict(engine)
    if out.get("embedding", "mechanical") in ("mechanical", "auto"):
        from .backends import resolve_embedding
        if resolve_embedding(out) == "mechanical":
            out.pop("embedding", None)
    # Kernel and memory options of the same model: omit their defaults to keep earlier fingerprints.
    if out.get("mace_cueq", "auto") == "auto":
        out.pop("mace_cueq", None)
    if out.get("uma_nitro", False) is False:
        out.pop("uma_nitro", None)
    if str(out.get("mlip", "")).lower() == "dft":
        from .qm import resolve_dft_options
        out["dft"] = resolve_dft_options(out.get("dft"))
    return out


def _expected_fp(cfg: dict, workdir: Path, stage: str, man: dict) -> str:
    """Fingerprint a stage from the config that affects it, its input-file signatures, and the stored
    fingerprint of the upstream stage (so an upstream rerun/change propagates)."""
    md = cfg.get("md") or {}
    eng = cfg.get("engine") or {}
    common_md = {k: md.get(k) for k in ("temperature_K", "pressure_bar", "friction_per_ps",
                                        "nonbonded_cutoff_nm", "constraints", "restraint_mask",
                                        "freeze_ml_region", "ml_restraint_k", "restraints", "preparation")}
    common_md["ml_region"] = cfg.get("ml_region")   # the ML-restraint set is part of the MM-prep identity
    # MM prep runs at the OpenMM platform precision (engine.md_precision), NOT the MLIP model precision
    # (engine.precision) — the prep box has no ML potential. Fingerprint the RESOLVED md_precision (not the
    # raw token): 'auto' resolves per mlip (double for ML/MM, mixed for mm), so a ML/MM<->mm switch at
    # md_precision:auto flips the real prep precision while the raw token stays 'auto'. Tracking `precision`
    # here would instead both miss that change and needlessly re-run prep on an MLIP-only precision edit.
    # (swarm/umbrella fingerprint the full engine dict.)
    from .backends import resolve_md_precision
    common_eng = {"platform": eng.get("platform"), "md_precision": resolve_md_precision(eng)}
    up = _UPSTREAM.get(stage)
    parts: dict = {"stage": stage, "up": man.get(up, "") if up else ""}
    if stage == "minimize":
        parts.update(sub=md.get("minimize"), md=common_md, eng=common_eng, topo=_sig(cfg.get("topology")),
                     r=_sig(cfg.get("reactant")), p=_sig(cfg.get("product")))
    elif stage == "equilibrate":
        parts.update(sub=md.get("equilibrate"), md=common_md, eng=common_eng)
    elif stage == "release":
        parts.update(sub=md.get("release"), md=common_md, eng=common_eng)
    elif stage in ("swarm", "umbrella"):
        parts.update(eng=_engine_fingerprint(eng), smwst=cfg.get("smwst"),
                     swarm=cfg.get("swarm"), fes=cfg.get("fes"),
                     cvs=cfg.get("cvs"), ml=cfg.get("ml_region"), k=cfg.get("restraint_force_k"))
        if stage == "swarm":
            parts["inter"] = [_sig(p) for p in (cfg.get("intermediates") or [])]
        else:
            parts["rxn"] = cfg.get("reaction_path")
    elif stage == "committor":
        explicit_ts = (cfg.get("committor") or {}).get("ts")
        if explicit_ts and not Path(explicit_ts).is_absolute():
            explicit_ts = Path(cfg.get("_root", workdir)) / explicit_ts
        parts.update(com=cfg.get("committor"), eng=_engine_fingerprint(eng),
                     cvs=cfg.get("cvs"), ml=cfg.get("ml_region"), topo=_sig(cfg.get("topology")),
                     source_states={s: man.get(s) for s in ("swarm", "umbrella")},
                     explicit_ts=_sig(explicit_ts))
    return _hash(parts)


def _done(workdir: Path, stage: str, cfg: Optional[dict] = None) -> bool:
    """True if the stage's sentinel(s) exist and (when cfg is given) the manifest fingerprint matches the
    current config/inputs/upstream. cfg=None falls back to existence-only (status display / no config)."""
    if not all(p.exists() for p in _expected(workdir, stage)):
        return False
    if cfg is None:
        return True
    return _load_manifest(workdir).get(stage) == _expected_fp(cfg, workdir, stage, _load_manifest(workdir))


def _mark_done(workdir: Path, stage: str, cfg: dict) -> None:
    """Record the stage fingerprint — only if its sentinel actually exists (so `--no-fes`, which writes no
    FES artifact, does not get marked complete)."""
    if not all(p.exists() for p in _expected(workdir, stage)):
        return
    man = _load_manifest(workdir)
    man[stage] = _expected_fp(cfg, workdir, stage, man)
    _save_manifest(workdir, man)


def _invalidate(workdir: Path, stages: List[str]) -> None:
    """Remove the given stages' sentinels and manifest entries (so they are recomputed, not skipped)."""
    man = _load_manifest(workdir)
    for st in dict.fromkeys(stages):
        for p in _expected(workdir, st):
            p.unlink(missing_ok=True)
        man.pop(st, None)
    _save_manifest(workdir, man)


def _downstream(stage: str) -> List[str]:
    """Stages made stale when ``stage`` is (re)run: later pipeline stages, plus — for shared MM prep — the
    other FES method and the committor; a method rerun invalidates the committor."""
    out: List[str] = []
    if stage in STAGES:
        out += STAGES[STAGES.index(stage) + 1:]
    if stage in MM_PREP:
        out += ["swarm", "umbrella", "committor"]
    if stage in ("swarm", "umbrella"):
        out.append("committor")
    return out


# --- stage execution ----------------------------------------------------------------------------------
def _run_one_stage(cfg: dict, wd: Path, stage: str, do_fes: bool, logger) -> None:
    from .stages import minimize, equilibrate, release, swarm
    if cfg.get("md", {}).get("preparation") == "input" and stage in ("minimize", "equilibrate", "release"):
        from .stages.prepared import copy_prepared_endpoints
        copy_prepared_endpoints(cfg, wd, stage, logger)
        return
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


def _execute(cfg: dict, wd: Path, stage: str, do_fes: bool, logger) -> None:
    """Run a stage, record its fingerprint, and invalidate everything downstream (which just became
    stale because this stage's output was regenerated)."""
    logger(f"=== {stage} ===")
    _run_one_stage(cfg, wd, stage, do_fes, logger)
    _mark_done(wd, stage, cfg)
    _invalidate(wd, _downstream(stage))


def _stage_index(stage: Optional[str], default: int) -> int:
    if stage is None:
        return default
    stage = _ALIAS.get(stage, stage)
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES} (or 'string')")
    return STAGES.index(stage)


def status(workdir: Path, cfg: Optional[dict] = None) -> Dict[str, bool]:
    return {s: _done(workdir, s, cfg) for s in STAGES}


def run_pipeline(cfg: dict, workdir: Path, from_stage: Optional[str] = None,
                 to_stage: Optional[str] = None, force: bool = False, do_fes: bool = True,
                 logger=print) -> Dict[str, bool]:
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    start = _stage_index(from_stage, 0)
    end = _stage_index(to_stage, len(STAGES) - 1)
    if start > end:
        raise ValueError(f"--from {from_stage!r} comes after --to {to_stage!r}")
    # An explicit --from means "redo from here even if unchanged". A bare run resumes: each stage is
    # skipped only if its fingerprint still matches (config/inputs/upstream unchanged).
    force_from = force or (from_stage is not None)
    for i in range(start, end + 1):
        stage = STAGES[i]
        if not force_from and _done(wd, stage, cfg):
            logger(f"[skip] {stage} (up to date)")
            continue
        _execute(cfg, wd, stage, do_fes, logger)
    return status(wd, cfg)


def run_single_stage(cfg: dict, workdir: Path, stage: str, force: bool = False,
                     logger=print) -> Dict[str, bool]:
    """`fescape <stage>`: run exactly one stage. Idempotent unless ``force`` (it does NOT force just
    because it is a single-stage command); a real rerun still invalidates downstream stages."""
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    stage = _ALIAS.get(stage, stage)
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    if not force and _done(wd, stage, cfg):
        logger(f"[skip] {stage} (up to date)")
    else:
        _execute(cfg, wd, stage, True, logger)
    return status(wd, cfg)


# --- shared MM-prep + the umbrella method (an alternative final FE step to the string method) ---------
def ensure_mm_prep(cfg: dict, workdir: Path, force: bool = False, logger=print) -> None:
    """Run minimize -> equilibrate -> release for both endpoints (idempotent unless ``force``)."""
    wd = Path(workdir)
    for stage in MM_PREP:
        if not force and _done(wd, stage, cfg):
            logger(f"[skip] {stage} (up to date)")
            continue
        _execute(cfg, wd, stage, True, logger)


def run_umbrella_pipeline(cfg: dict, workdir: Path, force: bool = False, do_fes: bool = True,
                          phase: str = "full", window: Optional[int] = None,
                          logger=print) -> Dict[str, bool]:
    """`fescape umbrella`: MM-prep (shared) then PMF along the user's fixed reaction coordinate."""
    from .stages import umbrella
    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    if phase not in ("full", "prepare", "window", "collect"):
        raise ValueError(f"unknown umbrella phase {phase!r}")
    if phase == "window":
        if window is None:
            raise ValueError("umbrella --phase window requires --window K")
        if not _done(wd, "release", cfg):
            raise RuntimeError("MM release stage is not current; run umbrella --phase prepare first")
        # A replacement window makes any prior combined FES and its committor stale immediately, even
        # though the preparation generation is unchanged.
        _invalidate(wd, ["umbrella", "committor"])
        umbrella.run_umbrella_window(cfg, wd, int(window), logger=logger)
        return {"umbrella": False}
    if window is not None:
        raise ValueError("--window is valid only with umbrella --phase window")
    if phase == "collect":
        if not _done(wd, "release", cfg):
            raise RuntimeError(
                "MM release stage is not current; refusing to recompute preparation during collect. "
                "Run umbrella --phase prepare explicitly before production windows."
            )
        _invalidate(wd, ["umbrella", "committor"])
        umbrella.collect_umbrella_method(cfg, wd, logger=logger)
        _mark_done(wd, "umbrella", cfg)
        return {"umbrella": _done(wd, "umbrella", cfg)}

    ensure_mm_prep(cfg, wd, force, logger)
    if phase == "prepare":
        _invalidate(wd, ["umbrella", "committor"])
        umbrella.prepare_umbrella_method(cfg, wd, logger=logger)
        return {"umbrella": False}

    if not force and _done(wd, "umbrella", cfg):
        logger("[skip] umbrella (up to date)")
    else:
        logger("=== umbrella ===")
        # Failure-safe: a failed estimator attempt must not leave the prior FES or its committor looking
        # current. The method directory keeps reusable preparation/window payloads; only publications go.
        _invalidate(wd, ["umbrella", "committor"])
        umbrella.run_umbrella_method(cfg, wd, do_fes=do_fes, logger=logger)
        _mark_done(wd, "umbrella", cfg)         # no-op if --no-fes wrote no FES sentinel
    return {"umbrella": umbrella.umbrella_output(wd).exists()}


def run_string_pipeline(cfg: dict, workdir: Path, force: bool = False, do_fes: bool = True,
                        phase: str = "full", window: Optional[int] = None,
                        logger=print) -> Dict[str, bool]:
    """`fescape string` with scheduler seams around path optimization and window sampling."""
    from .stages import swarm

    wd = Path(workdir)
    wd.mkdir(parents=True, exist_ok=True)
    if phase not in ("full", "prepare", "window", "collect"):
        raise ValueError(f"unknown string phase {phase!r}")
    if phase == "full":
        if window is not None:
            raise ValueError("--window is valid only with string --phase window")
        return run_pipeline(cfg, wd, force=force, do_fes=do_fes, logger=logger)
    if phase == "window":
        if window is None:
            raise ValueError("string --phase window requires --window K")
        if not _done(wd, "release", cfg):
            raise RuntimeError("MM release stage is not current; run string --phase prepare first")
        _invalidate(wd, ["swarm", "committor"])
        swarm.run_swarm_window(cfg, wd, int(window), logger=logger)
        return {"swarm": False}
    if window is not None:
        raise ValueError("--window is valid only with string --phase window")
    if phase == "collect":
        if not _done(wd, "release", cfg):
            raise RuntimeError(
                "MM release stage is not current; refusing to recompute preparation during collect. "
                "Run string --phase prepare explicitly before production windows."
            )
        _invalidate(wd, ["swarm", "committor"])
        swarm.collect_swarm_method(cfg, wd, logger=logger)
        _mark_done(wd, "swarm", cfg)
        return {"swarm": _done(wd, "swarm", cfg)}

    ensure_mm_prep(cfg, wd, force, logger)
    _invalidate(wd, ["swarm", "committor"])
    swarm.prepare_swarm_method(cfg, wd, logger=logger)
    return {"swarm": False}
