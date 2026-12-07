"""Pipeline orchestration logic — stage runners are stubbed so nothing touches OpenMM/MD.

Each stub records its call and writes the stage's sentinel output, so the real ``_done``/``status``
machinery (which checks those files) drives skip/force/--from behaviour exactly as in a real run.
"""
import pytest

from fescape.pipeline import (STAGES, status, run_pipeline, run_single_stage, run_umbrella_pipeline,
                              run_string_pipeline, _expected_fp, _stage_index)
from fescape.stages.minimize import min_output
from fescape.stages.equilibrate import eq_output
from fescape.stages.release import release_output
from fescape.stages.swarm import swarm_output


@pytest.fixture
def stubbed(monkeypatch, tmp_path):
    """Patch the four stage runners to record calls + create their sentinel outputs."""
    calls = []

    def touch(p):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")

    def fake_min(cfg, ep, wd, logger=print):
        calls.append(("minimize", ep)); touch(min_output(wd, ep))

    def fake_eq(cfg, ep, wd, logger=print):
        calls.append(("equilibrate", ep)); touch(eq_output(wd, ep))

    def fake_rel(cfg, ep, wd, logger=print):
        calls.append(("release", ep)); touch(release_output(wd, ep))

    def fake_swarm(cfg, wd, do_fes=True, logger=print):
        # the sentinel is the FES artifact, written only when do_fes (mirrors the real stage)
        calls.append(("swarm", do_fes))
        if do_fes:
            touch(swarm_output(wd))

    def fake_umbrella(cfg, wd, do_fes=True, logger=print):
        from fescape.stages.umbrella import umbrella_output
        calls.append(("umbrella", do_fes))
        if do_fes:
            touch(umbrella_output(wd))

    monkeypatch.setattr("fescape.stages.minimize.run_minimize", fake_min)
    monkeypatch.setattr("fescape.stages.equilibrate.run_equilibrate", fake_eq)
    monkeypatch.setattr("fescape.stages.release.run_release", fake_rel)
    monkeypatch.setattr("fescape.stages.swarm.run_swarm", fake_swarm)
    monkeypatch.setattr("fescape.stages.umbrella.run_umbrella_method", fake_umbrella)
    return calls, tmp_path


def _stage_names(calls):
    out = []
    for name, _ in calls:
        if name not in out:
            out.append(name)
    return out


def test_stage_order_is_fixed():
    assert STAGES == ["minimize", "equilibrate", "release", "swarm"]


def test_status_all_pending(tmp_path):
    assert status(tmp_path) == {s: False for s in STAGES}


def test_stage_index_validation():
    assert _stage_index(None, 0) == 0
    assert _stage_index("release", 0) == 2
    with pytest.raises(ValueError):
        _stage_index("nonsense", 0)


def test_full_run_executes_all_stages_in_order(stubbed):
    calls, wd = stubbed
    st = run_pipeline({}, wd, logger=lambda *a: None)
    assert _stage_names(calls) == STAGES
    assert all(st.values())
    # endpoint stages run for both R and P
    assert ("minimize", "R") in calls and ("minimize", "P") in calls


def test_idempotent_skip_on_rerun(stubbed):
    calls, wd = stubbed
    run_pipeline({}, wd, logger=lambda *a: None)
    calls.clear()
    run_pipeline({}, wd, logger=lambda *a: None)  # everything already done
    assert calls == []


def test_force_reruns_everything(stubbed):
    calls, wd = stubbed
    run_pipeline({}, wd, logger=lambda *a: None)
    calls.clear()
    run_pipeline({}, wd, force=True, logger=lambda *a: None)
    assert _stage_names(calls) == STAGES


def test_from_stage_forces_rerun_from_there(stubbed):
    calls, wd = stubbed
    run_pipeline({}, wd, logger=lambda *a: None)
    calls.clear()
    # --from release: reruns release + swarm even though their outputs exist, but NOT minimize/equilibrate
    run_pipeline({}, wd, from_stage="release", logger=lambda *a: None)
    assert _stage_names(calls) == ["release", "swarm"]


def test_to_stage_limits_end(stubbed):
    calls, wd = stubbed
    run_pipeline({}, wd, to_stage="equilibrate", logger=lambda *a: None)
    assert _stage_names(calls) == ["minimize", "equilibrate"]
    assert not swarm_output(wd).exists()


def test_from_after_to_raises(stubbed):
    _, wd = stubbed
    with pytest.raises(ValueError):
        run_pipeline({}, wd, from_stage="swarm", to_stage="minimize", logger=lambda *a: None)


def test_unknown_stage_name_raises(stubbed):
    _, wd = stubbed
    with pytest.raises(ValueError):
        run_pipeline({}, wd, from_stage="bogus", logger=lambda *a: None)


def test_no_fes_flag_propagates(stubbed):
    calls, wd = stubbed
    run_pipeline({}, wd, do_fes=False, logger=lambda *a: None)
    assert ("swarm", False) in calls


def test_no_fes_does_not_mark_swarm_complete(stubbed):
    # --no-fes runs the path but produces no FES artifact, so the swarm stage is NOT complete and a
    # later default (--fes) run must actually recompute it rather than skip.
    calls, wd = stubbed
    st = run_pipeline({}, wd, do_fes=False, logger=lambda *a: None)
    assert st["swarm"] is False and not swarm_output(wd).exists()
    calls.clear()
    run_pipeline({}, wd, do_fes=True, logger=lambda *a: None)
    assert ("swarm", True) in calls and swarm_output(wd).exists()


def test_from_stage_invalidates_downstream_sentinels(stubbed):
    # after a full run, re-running only equilibrate must invalidate the now-stale release+swarm outputs
    calls, wd = stubbed
    run_pipeline({}, wd, logger=lambda *a: None)
    assert release_output(wd, "R").exists() and swarm_output(wd).exists()
    calls.clear()
    run_pipeline({}, wd, from_stage="equilibrate", to_stage="equilibrate", logger=lambda *a: None)
    assert _stage_names(calls) == ["equilibrate"]                 # only equilibrate reran
    assert not release_output(wd, "R").exists()                  # downstream sentinels removed
    assert not swarm_output(wd).exists()
    # a subsequent bare run recomputes exactly the invalidated downstream stages
    calls.clear()
    run_pipeline({}, wd, logger=lambda *a: None)
    assert _stage_names(calls) == ["release", "swarm"]


def test_umbrella_pipeline_runs_mm_prep_then_umbrella(stubbed):
    from fescape.pipeline import run_umbrella_pipeline
    from fescape.stages.umbrella import umbrella_output
    calls, wd = stubbed
    st = run_umbrella_pipeline({}, wd, do_fes=True, logger=lambda *a: None)
    assert _stage_names(calls) == ["minimize", "equilibrate", "release", "umbrella"]
    assert st["umbrella"] and umbrella_output(wd).exists()
    # MM-prep is shared/idempotent: a second umbrella run skips prep, reruns only on force
    calls.clear()
    run_umbrella_pipeline({}, wd, do_fes=True, logger=lambda *a: None)
    assert calls == []


def test_umbrella_pipeline_force_reruns(stubbed):
    calls, wd = stubbed
    run_umbrella_pipeline({}, wd, logger=lambda *a: None)
    calls.clear()
    run_umbrella_pipeline({}, wd, force=True, logger=lambda *a: None)
    assert _stage_names(calls) == ["minimize", "equilibrate", "release", "umbrella"]


def test_umbrella_array_phases_mark_complete_only_at_collect(stubbed, monkeypatch):
    from fescape.stages.umbrella import umbrella_output
    from fescape.stages.ts import committor_output
    calls, wd = stubbed
    run_umbrella_pipeline(_CFG, wd, logger=lambda *a: None)  # establish current MM prep
    committor_output(wd).parent.mkdir(parents=True, exist_ok=True)
    committor_output(wd).write_text("stale")
    calls.clear()

    def prepare(cfg, workdir, logger=print):
        calls.append(("prepare", None))

    def window(cfg, workdir, index, logger=print):
        calls.append(("window", index))

    def collect(cfg, workdir, logger=print):
        calls.append(("collect", None))
        umbrella_output(workdir).parent.mkdir(parents=True, exist_ok=True)
        umbrella_output(workdir).write_text("fes")

    monkeypatch.setattr("fescape.stages.umbrella.prepare_umbrella_method", prepare)
    monkeypatch.setattr("fescape.stages.umbrella.run_umbrella_window", window)
    monkeypatch.setattr("fescape.stages.umbrella.collect_umbrella_method", collect)

    assert not run_umbrella_pipeline(_CFG, wd, phase="prepare", logger=lambda *a: None)["umbrella"]
    assert not committor_output(wd).exists()
    assert not run_umbrella_pipeline(_CFG, wd, phase="window", window=7,
                                     logger=lambda *a: None)["umbrella"]
    assert run_umbrella_pipeline(_CFG, wd, phase="collect", logger=lambda *a: None)["umbrella"]
    assert calls == [("prepare", None), ("window", 7), ("collect", None)]


def test_umbrella_collect_refuses_stale_prep_without_recomputing(stubbed, monkeypatch):
    calls, wd = stubbed
    collect_calls = []
    monkeypatch.setattr(
        "fescape.stages.umbrella.collect_umbrella_method",
        lambda cfg, workdir, logger=print: collect_calls.append(workdir),
    )

    with pytest.raises(RuntimeError, match="refusing to recompute preparation during collect"):
        run_umbrella_pipeline(_CFG, wd, phase="collect", logger=lambda *a: None)

    assert calls == []
    assert collect_calls == []


def test_string_array_phases_mark_complete_only_at_collect(stubbed, monkeypatch):
    calls, wd = stubbed
    run_pipeline(_CFG, wd, to_stage="release", logger=lambda *a: None)
    calls.clear()

    def prepare(cfg, workdir, logger=print):
        calls.append(("prepare_string", None))

    def window(cfg, workdir, index, logger=print):
        calls.append(("window_string", index))

    def collect(cfg, workdir, logger=print):
        calls.append(("collect_string", None))
        swarm_output(workdir).parent.mkdir(parents=True, exist_ok=True)
        swarm_output(workdir).write_text("fes")

    monkeypatch.setattr("fescape.stages.swarm.prepare_swarm_method", prepare)
    monkeypatch.setattr("fescape.stages.swarm.run_swarm_window", window)
    monkeypatch.setattr("fescape.stages.swarm.collect_swarm_method", collect)

    assert not run_string_pipeline(
        _CFG, wd, phase="prepare", logger=lambda *a: None)["swarm"]
    assert not run_string_pipeline(
        _CFG, wd, phase="window", window=7, logger=lambda *a: None)["swarm"]
    assert run_string_pipeline(
        _CFG, wd, phase="collect", logger=lambda *a: None)["swarm"]
    assert calls == [
        ("prepare_string", None), ("window_string", 7), ("collect_string", None)]


def test_string_collect_refuses_stale_prep_without_recomputing(stubbed, monkeypatch):
    calls, wd = stubbed
    collect_calls = []
    monkeypatch.setattr(
        "fescape.stages.swarm.collect_swarm_method",
        lambda cfg, workdir, logger=print: collect_calls.append(workdir),
    )

    with pytest.raises(RuntimeError, match="refusing to recompute preparation during collect"):
        run_string_pipeline(_CFG, wd, phase="collect", logger=lambda *a: None)

    assert calls == []
    assert collect_calls == []


def test_umbrella_window_rerun_invalidates_prior_fes_and_committor(stubbed, monkeypatch):
    from fescape.stages.umbrella import umbrella_output
    from fescape.stages.ts import committor_output

    _calls, wd = stubbed
    run_umbrella_pipeline(_CFG, wd, logger=lambda *a: None)
    committor_output(wd).parent.mkdir(parents=True, exist_ok=True)
    committor_output(wd).write_text("stale")
    assert umbrella_output(wd).exists() and committor_output(wd).exists()

    monkeypatch.setattr(
        "fescape.stages.umbrella.run_umbrella_window",
        lambda cfg, workdir, index, logger=print: None,
    )
    result = run_umbrella_pipeline(
        _CFG, wd, phase="window", window=3, logger=lambda *a: None)

    assert not result["umbrella"]
    assert not umbrella_output(wd).exists()
    assert not committor_output(wd).exists()


def test_concurrent_window_invalidation_uses_unique_manifest_temporaries(stubbed, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import json

    from fescape import pipeline
    from fescape.stages.umbrella import umbrella_output
    from fescape.stages.ts import committor_output

    _calls, wd = stubbed
    run_umbrella_pipeline(_CFG, wd, logger=lambda *a: None)
    committor_output(wd).parent.mkdir(parents=True, exist_ok=True)
    committor_output(wd).write_text("stale")
    monkeypatch.setattr(
        "fescape.stages.umbrella.run_umbrella_window",
        lambda cfg, workdir, index, logger=print: None,
    )

    with ThreadPoolExecutor(max_workers=12) as pool:
        results = list(pool.map(
            lambda i: run_umbrella_pipeline(
                _CFG, wd, phase="window", window=i, logger=lambda *a: None),
            range(48),
        ))

    assert results == [{"umbrella": False}] * 48
    assert not umbrella_output(wd).exists()
    assert not committor_output(wd).exists()
    manifest = pipeline._manifest_file(wd)
    json.loads(manifest.read_text())
    assert not list(manifest.parent.glob(f".{manifest.name}.*.tmp"))


def test_attempted_umbrella_reprepare_invalidates_old_publication(tmp_path):
    from fescape.stages.umbrella import _invalidate_published_preparation

    out = tmp_path / "d_umbrella"
    out.mkdir()
    marker = out / "preparation.json"
    marker.write_text('{"generation": "old"}')

    _invalidate_published_preparation(out)

    assert not marker.exists()


# --- fingerprint manifest: content-change detection, idempotent per-stage, cross-method invalidation ---
_CFG = {"md": {"minimize": {"steps": 1}, "equilibrate": {}, "release": {}}, "engine": {},
        "smwst": {}, "swarm": {}, "fes": {"window_steps": 100}, "cvs": [], "ml_region": [0],
        "restraint_force_k": 60.0}


def test_mechanical_embedding_compatibility_key_does_not_invalidate_preparation(tmp_path):
    base = {**_CFG, "engine": {"mlip": "uma", "method": "oniom"}}
    with_defaults = {
        **base,
        "engine": {**base["engine"], "embedding": "mechanical"},
    }
    assert _expected_fp(base, tmp_path, "umbrella", {}) == \
        _expected_fp(with_defaults, tmp_path, "umbrella", {})


def test_electrostatic_embedding_and_dft_options_enter_the_fingerprint(tmp_path):
    base = {**_CFG, "engine": {"mlip": "dft", "method": "oniom", "embedding": "electrostatic"}}
    mechanical = {**base, "engine": {**base["engine"], "embedding": "mechanical"}}
    tighter = {**base, "engine": {**base["engine"], "dft": {"conv_tol": 1e-11}}}
    defaults = {**base, "engine": {**base["engine"], "dft": {"conv_tol": 1e-10}}}
    fp = {name: _expected_fp(cfg, tmp_path, "umbrella", {})
          for name, cfg in (("base", base), ("mechanical", mechanical), ("tighter", tighter), ("defaults", defaults))}
    assert fp["base"] != fp["mechanical"] and fp["base"] != fp["tighter"]
    assert fp["base"] == fp["defaults"]


def test_config_change_reruns_only_affected_stage(stubbed):
    calls, wd = stubbed
    run_pipeline(_CFG, wd, logger=lambda *a: None)
    calls.clear()
    run_pipeline(_CFG, wd, logger=lambda *a: None)              # unchanged -> everything skipped
    assert calls == []
    cfg2 = {**_CFG, "fes": {"window_steps": 999}}               # changes only the swarm fingerprint
    run_pipeline(cfg2, wd, logger=lambda *a: None)
    assert _stage_names(calls) == ["swarm"]                     # MM prep still valid, only swarm reran


def test_upstream_config_change_reruns_downstream(stubbed):
    calls, wd = stubbed
    run_pipeline(_CFG, wd, logger=lambda *a: None)
    calls.clear()
    cfg2 = {**_CFG, "md": {**_CFG["md"], "minimize": {"steps": 999}}}   # changes minimize -> cascades
    run_pipeline(cfg2, wd, logger=lambda *a: None)
    assert _stage_names(calls) == STAGES                       # whole chain reruns


def test_single_stage_idempotent_unless_force(stubbed):
    calls, wd = stubbed
    run_single_stage(_CFG, wd, "minimize", logger=lambda *a: None)
    assert _stage_names(calls) == ["minimize"]
    calls.clear()
    run_single_stage(_CFG, wd, "minimize", logger=lambda *a: None)      # up to date -> skip, no deletion
    assert calls == []
    run_single_stage(_CFG, wd, "minimize", force=True, logger=lambda *a: None)
    assert _stage_names(calls) == ["minimize"]


def test_release_rerun_invalidates_both_methods_and_committor(stubbed):
    from fescape.stages.umbrella import umbrella_output
    from fescape.stages.ts import committor_output
    calls, wd = stubbed
    run_pipeline(_CFG, wd, logger=lambda *a: None)             # swarm
    run_umbrella_pipeline(_CFG, wd, logger=lambda *a: None)    # umbrella
    committor_output(wd).parent.mkdir(parents=True, exist_ok=True)
    committor_output(wd).write_text("x")                       # pretend committor ran
    assert swarm_output(wd).exists() and umbrella_output(wd).exists() and committor_output(wd).exists()
    run_single_stage(_CFG, wd, "release", force=True, logger=lambda *a: None)
    assert not swarm_output(wd).exists()                       # string method invalidated
    assert not umbrella_output(wd).exists()                    # umbrella method invalidated
    assert not committor_output(wd).exists()                   # committor invalidated
