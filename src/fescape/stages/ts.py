"""Stage — `fescape ts`: committor assessment of candidates from a prior string/umbrella run.

Finds the TS structure(s) written by `string`/`umbrella` (``ts.rst7`` for a concerted reaction, or
``ts_1.rst7``, ``ts_2.rst7`` … for multi-step), shoots unbiased trajectories, and reports per-point pB,
uncertainty and censoring. Running the stage does not itself certify a dynamical TS ensemble.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path
from typing import List

import numpy as np

from ..committor import committor_distribution
from ..tsextract import select_shooting_points, load_ts_meta
from ..render import atomic_write_text


def _json_safe(obj):
    """Replace non-finite floats (pB can be NaN when nothing commits) with None so the committor JSON is
    standard (strict parsers reject bare ``NaN``)."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def committor_output(workdir: Path) -> Path:
    return Path(workdir) / "d_committor" / "committor.json"


def _file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verify_sampling_model(method_dir, cfg, cvset):
    """Check recorded physical settings before interpreting an equilibrium-weighted ensemble."""
    path = Path(method_dir) / "engine.json"
    if not path.exists():
        return "unavailable; verify the sampling Hamiltonian separately"
    from dataclasses import asdict
    from ..engine_defaults import ENGINE_KW, merged
    from ..backends import resolve_mode, resolve_model, resolve_mlip, resolve_rigid_water
    saved = json.loads(path.read_text())
    previous = merged(ENGINE_KW, saved.get("engine", {}))
    current = merged(ENGINE_KW, cfg["engine"])
    for engine in (previous, current):
        engine["mode"] = resolve_mode(engine)
        engine["mlip"] = resolve_mlip(engine["mlip"])
        engine["rigid_water"] = resolve_rigid_water(engine)
        if engine["mode"] != "mm":
            engine["ml_model"] = resolve_model(engine["mlip"], engine["ml_model"])
    # Device/platform choices do not change the intended equilibrium measure. Numerical/dynamical
    # sensitivity still belongs in the study; all force-model and thermodynamic settings are checked.
    execution_keys = {"device", "platform", "md_precision", "mlip_compile", "embedding"}
    different = [k for k in ENGINE_KW if k not in execution_keys and previous[k] != current[k]]
    if current["mode"] == "mlmm" and saved.get("ml_atoms") != cfg["ml_region"]:
        different.append("ml_region")
    if saved.get("topology_sha256") and saved["topology_sha256"] != _file_digest(cfg["topology"]):
        different.append("topology contents")
    if saved.get("model_sha256"):
        model = current["ml_model"]
        if not model or not Path(model).is_file() or saved["model_sha256"] != _file_digest(model):
            different.append("ML checkpoint contents")
    current_cvs = json.loads(json.dumps([asdict(cv) for cv in cvset.cvs]))
    if "cvs" in saved and saved["cvs"] != current_cvs:
        different.append("cvs")
    if different:
        raise ValueError("shooting ensemble was sampled with different settings: " + ", ".join(different) +
                         ". Use the sampling model or equilibrate new windows under the requested model. "
                         "If the windows predate the flexible-water default, re-run string/umbrella under the current model.")
    return "recorded physical settings match"


def _locate_ts(workdir: Path, cfg: dict) -> List[Path]:
    com = cfg.get("committor") or {}
    if com.get("ts"):
        p = Path(com["ts"])
        if not p.is_absolute():
            p = Path(cfg.get("_root", workdir)) / com["ts"]
        return [p]
    found: List[Path] = []
    source = com.get("source", "auto")
    directories = {"umbrella": "d_umbrella", "string": "d_swarm"}
    for d in ([directories[source]] if source != "auto" else directories.values()):
        base = Path(workdir) / d
        if (base / "ts.rst7").exists():
            found.append(base / "ts.rst7")
        else:
            # numeric suffix order, NOT lexicographic: sorted() would place ts_10 before ts_2 and misalign
            # the positional per-TS `committor.basins`.
            found.extend(sorted(base.glob("ts_*.rst7"),
                                key=lambda p: int(p.stem.split("_")[1])))
    if source == "auto" and len({p.parent for p in found}) > 1:
        raise ValueError("both umbrella and string candidates exist; select committor.source: "
                         "umbrella or string (or pass --method)")
    return found


def run_committor_stage(cfg: dict, workdir: Path, logger=print, *, dry_run=False) -> Path:
    from fescape.cvsetup import build_cvset, read_state_ang
    from fescape.engines.openmm_nnpmm import OpenMMEngine

    ts_files = _locate_ts(Path(workdir), cfg)
    if not ts_files:
        raise FileNotFoundError(
            "no TS candidate found; run `fescape string` or `fescape umbrella` first "
            "(with record_stride > 0 so a candidate structure is extracted)")
    com = cfg["committor"]
    # Accept EITHER a global basin_R/basin_P pair OR a per-TS `basins` list (for a multi-step reaction,
    # TS1 commits to R<->I, TS2 to I<->P). Requiring the global pair even when `basins` is supplied made
    # the advertised multi-step form unusable on its own.
    _has_global = com.get("basin_R") is not None and com.get("basin_P") is not None
    if not _has_global and not com.get("basins"):
        raise ValueError("committor needs either global basin_R + basin_P, or a per-TS `basins` list")

    cvset = build_cvset(cfg["cvs"])
    ml_atoms = [int(a) for a in cfg["ml_region"]]
    out = Path(workdir) / "d_committor"
    out.mkdir(parents=True, exist_ok=True)

    n_points = 1 if com.get("ts") else int(com.get("n_shot_points", 50))
    n_shots, max_steps, check_every = int(com["n_shots"]), int(com["max_steps"]), int(com["check_every"])
    seed = int(com.get("seed", 90001))
    dt_fs = float(cfg["engine"].get("timestep_fs", 0.5))
    # A multi-step reaction needs ADJACENT basins per TS: TS1 commits to R or the intermediate, TS2 to the
    # intermediate or P. Applying one global R/P pair to every TS asks TS1 to reach a product it cannot
    # reach in one step, which reads as "uncommitted" or, worse, as a confident pB from the few shots that
    # ran the whole way. `committor.basins: [{basin_R:.., basin_P:..}, ...]` supplies them in TS order.
    basins = com.get("basins")
    if basins is not None:
        if len(basins) != len(ts_files):
            raise ValueError(
                f"committor.basins has {len(basins)} entry/entries but {len(ts_files)} transition state(s) "
                f"were extracted ({[p.name for p in ts_files]}). Give one {{basin_R, basin_P}} per TS, in "
                "order, or drop the key to use the single global basin_R/basin_P for all of them.")
        for j, b in enumerate(basins):
            if not (isinstance(b, dict) and "basin_R" in b and "basin_P" in b):
                raise ValueError(f"committor.basins[{j}] must be a mapping with basin_R and basin_P")

    def basins_for(j):
        return (basins[j]["basin_R"], basins[j]["basin_P"]) if basins else (com["basin_R"], com["basin_P"])

    results, plans = [], []
    for j, ts_path in enumerate(ts_files):
        b_R, b_P = basins_for(j)
        method_dir = ts_path.parent
        candidate = load_ts_meta(method_dir, logger=logger).get(ts_path.name, {})
        pos, box = read_state_ang(str(ts_path), cfg["topology"])
        source_check = _verify_sampling_model(method_dir, cfg, cvset) if n_points > 1 else "single structure"
        if n_points > 1:
            prefix = "umbrella" if method_dir.name == "d_umbrella" else "string"
            points = select_shooting_points(
                method_dir, prefix, cvset, n_points, barrier_s=candidate.get("barrier_s"),
                tol=float(com.get("selection_width", .05)), reweight=True, seed=seed + j)
            if not points:
                raise ValueError("no recorded shooting configurations; extend the relevant windows")
            from ..fes import KB_KCAL
            expected_kT = KB_KCAL * float(cfg["engine"].get("temperature_K", 300.))
            if any(not np.isclose(p.get("sampling_kT", expected_kT), expected_kT, rtol=1e-7)
                   for p in points):
                raise ValueError("committor temperature differs from the recorded umbrella ensemble")
        else:
            points = [{"positions_ang": pos, "box_ang": box, "weight": 1.,
                       "selection_method": "single_candidate_structure"}]
        weights = np.asarray([p.get("weight", 1.) for p in points], float)
        weights /= weights.sum()
        plan = {"ts": str(ts_path), "source": method_dir.name,
                "sampling_model_check": source_check,
                "n_structures_requested": n_points, "n_structures_selected": len(points),
                "effective_structures": float(1 / np.sum(weights**2)),
                "shots_per_structure": n_shots, "total_shots": n_shots * len(points),
                "max_time_ps_per_shot": max_steps * dt_fs / 1000.,
                "max_aggregate_time_ps": n_shots * len(points) * max_steps * dt_fs / 1000.,
                "basin_check_interval_fs": check_every * dt_fs,
                "selection": [{k: v for k, v in p.items() if k not in ("positions_ang", "box_ang")}
                              for p in points], "basin_R": b_R, "basin_P": b_P}
        plans.append(plan)
        atomic_write_text(out / "plan.json", json.dumps(_json_safe({"plans": plans}), indent=2, allow_nan=False))
        logger(f"[committor] {ts_path.name}: {len(points)}/{n_points} structures "
               f"(weight effective count {plan['effective_structures']:.1f}), "
               f"{n_shots} shots each = {plan['total_shots']}; maximum "
               f"{plan['max_time_ps_per_shot']:.3g} ps/shot, "
               f"{plan['max_aggregate_time_ps']:.3g} ps aggregate")
        if len(points) < n_points:
            logger("[committor] fewer recorded configurations than requested; inspect sampling coverage "
                   "before interpreting the distribution")
        if dry_run:
            continue
        # Completed configurations are reusable only for this exact starting ensemble and protocol.
        # Incomplete configurations are rerun; interrupted stochastic paths are not silently resumed
        # from coordinates without their velocities and random state.
        digest = hashlib.sha256()
        identity = {"protocol": 1, "plan": plan, "engine": cfg["engine"], "cvs": cfg["cvs"],
                    "ml_region": ml_atoms, "seed": seed}
        digest.update(json.dumps(identity, sort_keys=True).encode())
        from ..backends import resolve_mode, resolve_mlip, resolve_model
        if resolve_mode(cfg["engine"]) != "mm":
            model = resolve_model(resolve_mlip(cfg["engine"].get("mlip", "uma")),
                                  cfg["engine"].get("ml_model"))
            if model and Path(model).is_file():
                digest.update(_file_digest(model).encode())
        from importlib.metadata import PackageNotFoundError, version
        for package in ("openmm", "openmmml", "fairchem-core", "mace-torch", "orb-models", "pymbar"):
            try:
                digest.update((package + version(package)).encode())
            except PackageNotFoundError:
                pass
        for source_file in [Path(cfg["topology"]),
                            *sorted(Path(__file__).parent.parent.rglob("*.py"))]:
            if source_file.exists():
                digest.update(source_file.read_bytes())
        for point in points:
            digest.update(np.asarray(point["positions_ang"], dtype=float).tobytes())
            if point["box_ang"] is not None:
                digest.update(np.asarray(point["box_ang"], dtype=float).tobytes())
        checkpoint = out / "checkpoints" / (digest.hexdigest() + ".json")
        completed = json.loads(checkpoint.read_text())["per_point"] if checkpoint.exists() else []
        for previous in completed:
            if previous["pB"] is None:
                previous["pB"] = float("nan")
            previous["pB_ci95"] = [float("nan") if x is None else x for x in previous["pB_ci95"]]

        def save_points(per_point):
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_text(checkpoint, json.dumps(_json_safe({"plan": plan, "per_point": per_point}),
                                                      indent=2, allow_nan=False))

        engine = None
        try:
            if len(completed) < len(points):
                engine = OpenMMEngine(cvset, cfg["topology"], ml_atoms, coords=str(ts_path),
                                      engine_kw=cfg["engine"])
                set_seed = getattr(engine, "set_integrator_seed", None)
                if set_seed is not None:
                    set_seed(seed + 104729 * j + 1009 * len(completed))
                first = points[len(completed)]
                engine.build(positions_ang=first["positions_ang"], box_ang=first["box_ang"])
            else:
                logger(f"[committor] reusing {len(completed)} completed configurations")
            res = committor_distribution(
                engine, cvset, points, b_R, b_P, n_shots, max_steps, check_every, logger=logger,
                base_seed=seed + 104729 * j, completed_points=completed, on_point=save_points)
            res["ts"] = str(ts_path)
            res["candidate"] = candidate or {"candidate_kind": "unspecified_structure",
                                             "scientific_status": "candidate"}
            res["n_shot_points_requested"] = n_points
            res["n_shot_points_used"] = len(points)
            res["plan"] = plan
            res["checkpoint"] = str(checkpoint)
            res["basin_R"], res["basin_P"] = b_R, b_P
            from ..analysis import plot_committor
            figure = out / f"committor_{method_dir.name}_{ts_path.stem}.png"
            try:
                plot_committor(res, figure)
                res["figure"] = figure.name
            except ImportError:
                logger("[committor] install matplotlib to save the diagnostic figure")
            screen = res["assessment"]
            k = screen["n_points_ci95_below_half"] + screen["n_points_ci95_above_half"]
            logger(f"[ts] {ts_path.name}: ensemble {res['ensemble']['status']}; pointwise screen "
                   f"{k}/{screen['n_points_with_ci95']} intervals exclude 0.5 "
                   f"(about {screen['expected_pointwise_exclusions_if_all_half']:.1f} expected by chance at q=0.5); "
                   "TSE validation remains unassigned")
            results.append(res)

        finally:
            if engine is not None:
                engine.close()

    if dry_run:
        logger(f"[committor] plan -> {out / 'plan.json'}; no shooting performed")
        return out / "plan.json"
    atomic_write_text(out / "committor.json", json.dumps({"committor": _json_safe(results)},
                                                        indent=2, allow_nan=False))
    _write_report(out, results)
    from ..pipeline import _mark_done
    _mark_done(Path(workdir), "committor", cfg)
    logger(f"[ts] committor -> {committor_output(workdir)}")
    return committor_output(workdir)


def _write_report(out, results):
    lines = ["# Committor assessment", "",
             "Each configuration was released without the umbrella/string bias, with fresh velocities. "
             "R/P refer to the first detected basin entry. The PMF maximum supplies candidates; "
             "this report does not automatically certify a transition-state ensemble.", ""]
    for result in results:
        lines += [f"## {Path(result['ts']).parent.name}/{Path(result['ts']).name}", ""]
        if result.get("figure"):
            lines += [f"![Pointwise committors and weighted histogram]({result['figure']})", ""]
        ensemble = result["ensemble"]
        screen = result["assessment"]
        k = screen["n_points_ci95_below_half"] + screen["n_points_ci95_above_half"]
        lines += [f"- Configurations: {ensemble['n_structures']} "
                  f"(weight effective count {ensemble.get('effective_structures', 0):.1f}).",
                  f"- Assessment: {ensemble['status']}.",
                  f"- Pointwise screen: {k}/{screen['n_points_with_ci95']} intervals exclude 0.5 "
                  f"(about {screen['expected_pointwise_exclusions_if_all_half']:.1f} expected by chance if all were 0.5).",
                  f"- {ensemble.get('next_action', '')}", ""]
        if "mean" in ensemble:
            lo, hi = ensemble["mean_ci95"]
            lines += [f"Weighted mean qP: {ensemble['mean']:.3f} "
                      f"(configuration-bootstrap 95% interval {lo:.3f}–{hi:.3f}). "
                      f"Observed standard deviation: {ensemble['observed_std']:.3f}; "
                      f"shot-noise-corrected estimate: {ensemble['intrinsic_std']:.3f}.", ""]
        lines += ["| Structure | Frame/window | Weight | P / R / unresolved | qP | 95% interval |",
                  "|---:|---|---:|---|---:|---|"]
        for i, p in enumerate(result["per_point"]):
            q = p["pB"]
            qtext = f"{q:.3f}" if q is not None and np.isfinite(q) else "unresolved"
            lo, hi = p["pB_ci95"]
            ci = f"{lo:.3f}–{hi:.3f}" if lo is not None and np.isfinite(lo) else "—"
            lines.append(f"| {i + 1} | {p.get('frame', 'candidate')}/{p.get('window', '—')} | "
                         f"{p.get('weight', 1.):.4f} | {p['n_P']} / {p['n_R']} / "
                         f"{p['n_uncommitted']} | {qtext} | {ci} |")
        lines += ["", "Intervals on individual configurations are pointwise and conditional on "
                  "observed commitment. Unresolved trajectories can bias those conditional estimates. "
                  "Ensemble uncertainty assumes independent configuration sampling and treats the "
                  "estimated MBAR weights as fixed; verify slow degrees of freedom and independent "
                  "sampling blocks separately.", ""]
    atomic_write_text(out / "committor.md", "\n".join(lines))
