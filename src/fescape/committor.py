"""Committor (pB) analysis for `fescape ts`.

From a candidate structure, shoot many short UNBIASED trajectories with fresh random
Maxwell-Boltzmann velocities and classify each as reaching the reactant (R) or product (P) basin.
pB = n_P / (n_P + n_R) is conditional on commitment within the observation time. Repeated velocity
draws estimate a configuration's velocity-averaged committor. The distribution over configurations,
its uncertainty and censoring must be inspected; a pooled mean near 0.5 does not validate a TS ensemble.

Basins are CV-space predicates from the config, e.g.::

    committor:
      basin_R: {cv: phi, op: '<', val: -1.0}     # single condition, or
      basin_P: [{cv: phi, op: '>', val: 0.5}, {cv: psi, op: '<', val: 0.0}]   # AND of conditions
"""
from __future__ import annotations

from typing import List

import numpy as np

_OPS = {"<": lambda a, b: a < b, "lt": lambda a, b: a < b,
        ">": lambda a, b: a > b, "gt": lambda a, b: a > b}


def in_basin(cv_vec: np.ndarray, basin, cv_names: List[str]) -> bool:
    """True if the CV vector satisfies every condition of ``basin`` (a dict or list of dicts)."""
    conds = basin if isinstance(basin, (list, tuple)) else [basin]
    for c in conds:
        ref = c["cv"]
        idx = int(ref) if isinstance(ref, int) else cv_names.index(ref)
        op = _OPS.get(str(c["op"]))
        if op is None:
            raise ValueError(f"committor basin op {c['op']!r} not one of {sorted(_OPS)}")
        if not op(float(cv_vec[idx]), float(c["val"])):
            return False
    return True


def shoot_committor(engine, cvset, positions_ang, basin_R, basin_P, n_shots: int, max_steps: int,
                    check_every: int, base_seed: int = 90001, logger=print, *, box_ang=None) -> dict:
    """Shoot from fixed coordinates and cell, with fresh equilibrium velocities each time.

    ``box_ang`` contains row vectors in Angstrom. If omitted, the engine's initial cell is restored on
    every shot. This also prevents a barostat's last cell from becoming the next shot's initial cell.
    """
    if check_every < 1:
        raise ValueError(f"committor check_every must be >= 1 (got {check_every})")
    if n_shots < 1 or max_steps < 1:
        raise ValueError("committor n_shots and max_steps must be >= 1")
    cv_names = cvset.names
    initial_box = engine.get_box() if box_ang is None else box_ang
    initial_box = None if initial_box is None else np.array(initial_box, dtype=float, copy=True)
    positions_ang = np.array(positions_ang, dtype=float, copy=True)
    n_R = n_P = n_U = 0
    n_start_in_basin = 0
    outcomes: List[str] = []
    outcome_steps: List[int] = []
    for shot in range(n_shots):
        if initial_box is not None:
            engine.set_box(initial_box.copy())
        engine.set_positions(positions_ang)
        engine.clear_restraints()
        engine.thermalize(base_seed + 7919 * shot)   # fresh random velocities each shot
        # Classify at t=0. A shooting point already sitting in a basin has committor 0 or 1 by definition
        # (first-hitting time zero); propagating it and recording where it ENDS up would mis-score it (a
        # start-in-P shot that later wanders into R would be counted R). Assign its basin immediately and
        # do not propagate.
        z0 = engine.cv()
        p0, r0 = in_basin(z0, basin_P, cv_names), in_basin(z0, basin_R, cv_names)
        if p0 and r0:
            raise ValueError(f"committor basin_R and basin_P both match the shooting point at CV "
                             f"{np.asarray(z0)}; the basins overlap — make them disjoint.")
        if p0 or r0:
            n_start_in_basin += 1
            outcome = "P" if p0 else "R"
            outcomes.append(outcome)
            outcome_steps.append(0)
            n_P += p0; n_R += r0
            continue
        outcome = "U"
        steps = 0
        while steps < max_steps:
            chunk = min(check_every, max_steps - steps)   # clamp the last chunk so total <= max_steps
            engine.run(chunk)
            steps += chunk
            z = engine.cv()
            in_P, in_R = in_basin(z, basin_P, cv_names), in_basin(z, basin_R, cv_names)
            if in_P and in_R:  # ambiguous: overlapping basin definitions would silently bias pB
                raise ValueError(f"committor basin_R and basin_P both match at CV {np.asarray(z)}; "
                                 "the basins overlap — make basin_R and basin_P disjoint.")
            if in_P:
                outcome = "P"; break
            if in_R:
                outcome = "R"; break
        outcomes.append(outcome)
        outcome_steps.append(steps)
        n_P += outcome == "P"; n_R += outcome == "R"; n_U += outcome == "U"
    committed = n_R + n_P
    pB = n_P / committed if committed else float("nan")
    # pB is conditional on committing within max_steps. With few committed shots it can read 0.000 or
    # 1.000 — or a perfect 0.500 — on almost no evidence, so the committed fraction and a binomial
    # standard error travel WITH the number and the caller can gate on them.
    frac = committed / n_shots if n_shots else 0.0
    se = float(np.sqrt(pB * (1.0 - pB) / committed)) if committed else float("nan")
    # Wilson 95% interval, not the Wald sqrt(p(1-p)/n): the Wald half-width is 0 at pB=0 or 1 (e.g. 40/40
    # to P would report +-0.000), which reads as false certainty. Wilson stays finite at the boundaries.
    ci_lo = ci_hi = float("nan")
    if committed:
        z = 1.959963985
        d = 1.0 + z * z / committed
        c = pB + z * z / (2 * committed)
        h = z * np.sqrt(pB * (1 - pB) / committed + z * z / (4 * committed * committed))
        ci_lo, ci_hi = float((c - h) / d), float((c + h) / d)
    logger(f"[committor] pB={pB:.3f} (Wilson95 {ci_lo:.3f}-{ci_hi:.3f}; Wald +-{se:.3f}) "
           f"(P={n_P}, R={n_R}, uncommitted={n_U}/{n_shots}, committed {100 * frac:.0f}%)")
    if committed < max(5, n_shots // 4):
        logger(f"[committor] WARNING: only {committed}/{n_shots} shots committed within max_steps "
               f"({max_steps}); pB is a finite-time conditional probability, not the committor. "
               "Increase committor.max_steps and review the declared basin definitions.")
    if n_start_in_basin:
        logger(f"[committor] WARNING: {n_start_in_basin}/{n_shots} shooting points were ALREADY inside a "
               "basin at t=0; this point is not a dividing-surface candidate for those basins.")
    result = {"pB": pB, "pB_stderr": se, "pB_ci95": [ci_lo, ci_hi], "n_P": n_P, "n_R": n_R,
              "n_uncommitted": n_U, "n_shots": n_shots, "committed_fraction": frac,
              "censored_fraction": n_U / n_shots,
              # Empirical bounds assigning all unresolved shots to R or P, not a confidence interval.
              "pB_censoring_bounds": [n_P / n_shots, (n_P + n_U) / n_shots],
              "n_start_in_basin": n_start_in_basin, "outcomes": outcomes,
              "outcome_steps": outcome_steps, "max_steps": max_steps, "check_every": check_every,
              "base_seed": base_seed, "box_ang": initial_box.tolist() if initial_box is not None else None,
              "estimand": "product_fraction_conditional_on_commitment_within_max_steps",
              "scientific_status": "committor_screen"}
    result["assessment"] = assess_committor_points([result])
    return result


def assess_committor_points(per_point: list[dict]) -> dict:
    """Summarize pointwise evidence without an automatic TS certification threshold.

    Wilson intervals describe each configuration separately, conditional on observed commitment.
    Their overlap with 0.5 is a compatibility diagnostic, not proof of equivalence or a simultaneous
    ensemble test. No inference is made from the ensemble mean alone.
    """
    n_low = n_high = n_compatible = n_unresolved = 0
    widths = []
    expected = 0.0
    exclusion_probabilities = {}
    for point in per_point:
        lo, hi = point["pB_ci95"]
        if not np.isfinite(lo) or not np.isfinite(hi):
            n_unresolved += 1
            continue
        widths.append(float(hi - lo))
        n_low += hi < 0.5
        n_high += lo > 0.5
        n_compatible += lo <= 0.5 <= hi
        n = int(point["n_shots"] - point["n_uncommitted"])
        if n not in exclusion_probabilities:
            from scipy.stats import binom, norm
            counts = np.arange(n + 1)
            # Wilson inclusion of 0.5 equals acceptance of the two-sided 95% score test.
            excluded = np.abs(counts - n / 2) > norm.ppf(0.975) * np.sqrt(n / 4)
            exclusion_probabilities[n] = float(binom.pmf(counts[excluded], n, 0.5).sum())
        expected += exclusion_probabilities[n]
    n_censored = sum(point["n_uncommitted"] for point in per_point)
    n_shots = sum(point["n_shots"] for point in per_point)
    n_start = sum(point["n_start_in_basin"] for point in per_point)
    if not per_point or n_unresolved == len(per_point):
        status = "insufficient_data"
    elif n_censored:
        status = "censored_inconclusive"
    elif n_low and n_high:
        status = "heterogeneous_committors"
    elif n_start:
        status = "starts_in_basin"
    elif n_low or n_high:
        status = "pointwise_half_committor_inconsistency"
    else:
        status = "compatible_but_unvalidated"
    n_ci = len(widths)
    note = (f"{int(n_low + n_high)} of {n_ci} pointwise 95% intervals exclude 0.5; "
            f"about {expected:.1f} are expected by chance if every configuration had committor 0.5. "
            "Use ensemble.intrinsic_variance_ci95 to judge heterogeneity; inspect censoring separately.")
    return {"status": status, "dynamical_tse_validated": False,
            "status_scope": "pointwise_ci_count_screen; not a simultaneous test and not an ensemble verdict",
            "status_note": note, "n_points_with_ci95": n_ci,
            "expected_pointwise_exclusions_if_all_half": expected,
            "n_points": len(per_point), "n_points_ci95_below_half": int(n_low),
            "n_points_ci95_above_half": int(n_high),
            "n_points_ci95_contains_half": int(n_compatible),
            "n_points_without_committed_shots": n_unresolved,
            "max_pointwise_ci95_width": max(widths) if widths else None,
            "n_shots": n_shots, "n_uncommitted": n_censored,
            "committed_fraction": (n_shots - n_censored) / n_shots if n_shots else 0.0,
            "n_start_in_basin": n_start, "interval_scope": "pointwise_not_simultaneous",
            "interpretation": "Diagnostic screen only; inspect per-point uncertainty, censoring and "
                              "configuration sampling. A mean of 0.5 or CI overlap does not validate a TSE."}


def committor_distribution(engine, cvset, points, basin_R, basin_P, n_shots: int, max_steps: int,
                           check_every: int, logger=print, *, base_seed: int = 90001,
                           completed_points=None, on_point=None) -> dict:
    """Committor distribution over a shooting-point ensemble near the barrier.

    Points may be coordinate arrays, or dictionaries with ``positions_ang`` and ``box_ang`` (3x3 row
    vectors). Array inputs share the engine's initial box. Recorded periodic frames require their own
    boxes; carrying only coordinates would change the starting physical state.
    """
    per_point = list(completed_points or [])
    if len(per_point) > len(points):
        raise ValueError("more completed shooting points than selected configurations")
    initial_box = engine.get_box() if engine is not None else None
    initial_box = None if initial_box is None else np.array(initial_box, dtype=float, copy=True)
    for pi, point in enumerate(points):
        if pi < len(completed_points or []):
            continue
        if isinstance(point, dict):
            pos, box = point["positions_ang"], point["box_ang"]
            if box is None and initial_box is not None:
                raise ValueError("periodic committor shooting frame has no recorded box")
            metadata = {k: v for k, v in point.items() if k not in ("positions_ang", "box_ang")}
        else:
            pos, box, metadata = point, initial_box, {}
        res = shoot_committor(engine, cvset, pos, basin_R, basin_P, n_shots, max_steps, check_every,
                              base_seed=base_seed + 1009 * pi, logger=lambda *_: None, box_ang=box)
        logger(f"[committor] point {pi:2d}: pB={res['pB']:.3f} "
               f"(P={res['n_P']}, R={res['n_R']}, U={res['n_uncommitted']})")
        res.update(metadata)
        res["point_index"] = pi
        per_point.append(res)
        if on_point is not None:
            on_point(per_point)
    valid = [p for p in per_point if np.isfinite(p["pB"])]
    pBs = np.array([p["pB"] for p in valid])
    weights = np.array([p.get("weight", 1.) for p in valid])
    mean = float(np.average(pBs, weights=weights)) if pBs.size else float("nan")
    std = float(np.sqrt(np.average((pBs - mean)**2, weights=weights))) if pBs.size else float("nan")
    logger(f"[committor] distribution over {len(points)} points: <pB>={mean:.3f} "
           f"(weighted std {std:.3f})")
    assessment = assess_committor_points(per_point)
    k = assessment["n_points_ci95_below_half"] + assessment["n_points_ci95_above_half"]
    logger(f"[committor] pointwise screen: {assessment['status']} "
           f"({k}/{assessment['n_points_with_ci95']} intervals exclude 0.5, about "
           f"{assessment['expected_pointwise_exclusions_if_all_half']:.1f} expected by chance); "
           "no automatic TSE validation")
    return {"pB_mean": mean, "pB_std": std,
            "mean_scope": "configuration-weighted; conditional on observed commitment when censored",
            "n_points": len(points), "pB_distribution": [p["pB"] for p in per_point],
            "per_point": per_point, "assessment": assessment,
            "ensemble": summarize_ensemble(per_point, seed=base_seed),
            "scientific_status": "committor_screen"}


def summarize_ensemble(points, *, seed=90001, n_bootstrap=1000):
    """Weighted configuration statistics, separating shot noise from intrinsic variation.

    Importance weights describe the selected finite configuration ensemble. The noise subtraction is
    unbiased over independent binomial shots conditional on those configurations/weights. Bootstrap
    resamples configurations uniformly, keeping their importance weights, then renormalizes. It does
    not include MBAR-weight uncertainty or unobserved slow modes. No automatic TSE certification.
    """
    m = len(points)
    raw_weights = np.asarray([p.get("weight", 1.) for p in points], float)
    if not m:
        return {"status": "insufficient_structures", "n_structures": 0}
    if np.any(~np.isfinite(raw_weights)) or np.any(raw_weights <= 0):
        raise ValueError("configuration weights must be finite and positive")
    weights = raw_weights / raw_weights.sum()
    counts = np.asarray([p["n_shots"] for p in points], int)
    pcounts = np.asarray([p["n_P"] for p in points], int)
    unresolved = np.asarray([p["n_uncommitted"] for p in points], int)
    if np.any(counts < 1) or np.any(pcounts < 0) or np.any(unresolved < 0) or np.any(pcounts + unresolved > counts):
        raise ValueError("invalid committor outcome counts")
    if n_bootstrap < 1:
        raise ValueError("n_bootstrap must be positive")
    out = {"n_structures": m, "configuration_weights": weights.tolist(),
           "effective_structures": float(1 / np.sum(weights**2)),
           "max_censored_fraction": float(np.max(unresolved / counts)),
           "weighted_censoring_bounds": [float(weights @ (pcounts / counts)),
                                           float(weights @ ((pcounts + unresolved) / counts))],
           "weight_scope": "selected_configurations; conditional on estimated MBAR weights",
           "dynamical_tse_validated": False}
    if np.any(unresolved):
        return {**out, "status": "censored_inconclusive",
                "next_action": "Extend the shooting horizon for unresolved configurations; "
                               "the committed-only distribution may be biased."}
    if m < 2 or np.any(counts < 2):
        return {**out, "status": "insufficient_structures_or_shots",
                "next_action": "Use multiple configurations and at least two shots each to estimate spread."}
    estimates = pcounts / counts

    def moments(p, w, n):
        w = w / w.sum(axis=-1, keepdims=True)
        mean = np.sum(w * p, axis=-1)
        variance = np.sum(w * (p - mean[..., None])**2, axis=-1)
        noise = np.sum(w * (1 - w) * p * (1 - p) / (n - 1), axis=-1)
        return mean, variance, variance - noise

    mean, observed, intrinsic = moments(estimates, weights, counts)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, m, size=(n_bootstrap, m))
    boot_mean, _, boot_variance = moments(estimates[draws], raw_weights[draws], counts[draws])
    hist, edges = np.histogram(estimates, bins=np.linspace(0, 1, 11), weights=weights)
    return {**out, "status": "distribution_estimated",
            "mean": float(mean), "mean_ci95": np.quantile(boot_mean, [.025, .975]).tolist(),
            "observed_std": float(np.sqrt(observed)),
            "intrinsic_variance": float(intrinsic),
            "intrinsic_std": float(np.sqrt(max(0., intrinsic))),
            "intrinsic_variance_ci95": np.quantile(boot_variance, [.025, .975]).tolist(),
            "histogram_edges": edges.tolist(), "histogram_probability": hist.tolist(),
            "bootstrap_unit": "configuration; uniform resampling with retained importance weights",
            "n_bootstrap": n_bootstrap,
            "next_action": "Inspect the center and intrinsic spread around 0.5, pointwise uncertainty, "
                           "and agreement across independent sampling blocks. A pooled mean or "
                           "confidence interval containing 0.5 alone does not validate a TSE."}
