"""Plan-only, physical-time settings, source selection, and restart-safe reporting."""
import json
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner


def test_ambiguous_method_requires_explicit_source(tmp_path):
    from fescout.stages.ts import _locate_ts
    for name in ('d_umbrella', 'd_swarm'):
        path = tmp_path / name
        path.mkdir()
        (path / 'ts.rst7').write_text('candidate')
    with pytest.raises(ValueError, match='both umbrella and string'):
        _locate_ts(tmp_path, {'committor': {}})
    result = _locate_ts(tmp_path, {'committor': {'source': 'string'}})
    assert result == [tmp_path / 'd_swarm/ts.rst7']


def test_committor_alias_has_same_planning_options():
    from fescout.cli import main
    for command in ('ts', 'committor'):
        result = CliRunner().invoke(main, [command, '--help'])
        assert result.exit_code == 0
        assert '--dry-run' in result.output and '--method' in result.output


def test_plan_does_not_construct_engine(tmp_path, monkeypatch):
    from fescout import cvsetup
    from fescout.stages import ts
    from fescout.engines.openmm_nnpmm import OpenMMEngine
    from fescout.cv import CVSet, CollectiveVariable
    path = tmp_path / 'd_umbrella'
    path.mkdir()
    (path / 'ts.rst7').write_text('candidate')
    monkeypatch.setattr(cvsetup, 'read_state_ang', lambda *a: (np.zeros((2, 3)), np.eye(3)*10))
    monkeypatch.setattr(OpenMMEngine, '__init__', lambda *a, **k: pytest.fail('MD engine constructed'))
    cfg = {'topology': 'unused', 'cvs': [{'kind': 'distance', 'atoms': [[0, 1]], 'name': 'x'}],
           'ml_region': [], 'engine': {'timestep_fs': .5},
           'committor': {'n_shot_points': 1, 'n_shots': 100, 'max_steps': 4000, 'check_every': 1,
                         'basin_R': {'cv': 'x', 'op': '<', 'val': 1.},
                         'basin_P': {'cv': 'x', 'op': '>', 'val': 2.}}}
    plan_path = ts.run_committor_stage(cfg, tmp_path, dry_run=True, logger=lambda *a: None)
    plan = json.loads(plan_path.read_text())['plans'][0]
    assert plan['total_shots'] == 100
    assert plan['max_time_ps_per_shot'] == 2.
    assert plan['max_aggregate_time_ps'] == 200.
    assert not ts.committor_output(tmp_path).exists()


def test_committor_fingerprint_changes_with_protocol(tmp_path):
    from fescout.pipeline import _expected_fp
    cfg = {'engine': {'mode': 'mm', 'mlip': 'mm'}, 'committor': {'n_shots': 100}}
    first = _expected_fp(cfg, tmp_path, 'committor', {})
    cfg['committor']['n_shots'] = 200
    assert _expected_fp(cfg, tmp_path, 'committor', {}) != first
    second = _expected_fp(cfg, tmp_path, 'committor', {})
    assert _expected_fp(cfg, tmp_path, 'committor', {'umbrella': 'changed'}) != second


def test_committor_fingerprint_resolves_explicit_ts_from_config_directory(tmp_path):
    from fescout.pipeline import _expected_fp
    ts = tmp_path / 'candidate.rst7'
    ts.write_text('initial structure')
    cfg = {'_root': str(tmp_path), 'engine': {'mode': 'mm', 'mlip': 'mm'},
           'committor': {'ts': ts.name}}
    initial = _expected_fp(cfg, tmp_path / 'run', 'committor', {})
    ts.write_text('a replacement structure at the same path')
    assert _expected_fp(cfg, tmp_path / 'run', 'committor', {}) != initial


def test_pure_ml_provenance_uses_all_atoms_not_config_subset(tmp_path):
    from dataclasses import asdict
    from fescout.cvsetup import build_cvset
    from fescout.stages.ts import _verify_sampling_model, _file_digest
    topology = tmp_path / 'input.pdb'
    topology.write_text('a fixed two-atom topology')
    cvset = build_cvset([{'kind': 'distance', 'atoms': [[0, 1]], 'name': 'x'}])
    cfg = {'topology': str(topology), 'engine': {'mode': 'ml', 'mlip': 'uma'}, 'ml_region': []}
    info = {'engine': cfg['engine'], 'mode': 'ml', 'ml_atoms': [0, 1], 'input_atom_count': 2,
            'cvs': [asdict(cv) for cv in cvset.cvs], 'topology_sha256': _file_digest(topology)}
    (tmp_path / 'engine.json').write_text(json.dumps(info))
    assert _verify_sampling_model(tmp_path, cfg, cvset) == 'recorded physical settings match'
    topology.write_text('different atoms at the same input path')
    with pytest.raises(ValueError, match='topology contents'):
        _verify_sampling_model(tmp_path, cfg, cvset)


def test_same_model_path_with_different_contents_is_rejected(tmp_path):
    from fescout.cvsetup import build_cvset
    from fescout.stages.ts import _verify_sampling_model, _file_digest
    model = tmp_path / 'model.pt'
    model.write_bytes(b'old model')
    old_hash = _file_digest(model)
    cfg = {'engine': {'mode': 'mlmm', 'mlip': 'uma', 'ml_model': str(model)}, 'ml_region': [0]}
    info = {'engine': cfg['engine'], 'ml_atoms': [0], 'model_sha256': old_hash}
    (tmp_path / 'engine.json').write_text(json.dumps(info))
    model.write_bytes(b'new model')
    cvset = build_cvset([{'kind': 'distance', 'atoms': [[0, 1]], 'name': 'x'}])
    with pytest.raises(ValueError, match='ML checkpoint contents'):
        _verify_sampling_model(tmp_path, cfg, cvset)


def test_parallel_collect_checks_and_publishes_contributing_model_identity(tmp_path):
    from fescout.parallel import _collect_engine_provenance
    first = {'mode': 'mlmm', 'engine': {'mode': 'mlmm', 'platform': 'CUDA', 'link_mode': 'fixed'},
             'ml_atoms': [0], 'model_sha256': 'same', 'topology_sha256': 'same topology'}
    for i in range(2):
        directory = tmp_path / '_windows' / f'window_{i:04d}'
        directory.mkdir(parents=True)
        info = json.loads(json.dumps(first))
        if i:
            info['engine']['platform'] = 'OpenCL'
        (directory / 'engine.json').write_text(json.dumps(info))
    _collect_engine_provenance(tmp_path, 2)
    published = json.loads((tmp_path / 'engine.json').read_text())
    assert published['source_window_count'] == 2
    other = tmp_path / '_windows/window_0001/engine.json'
    info['model_sha256'] = 'different'
    other.write_text(json.dumps(info))
    with pytest.raises(RuntimeError, match='different model'):
        _collect_engine_provenance(tmp_path, 2)
    assert not (tmp_path / 'engine.json').exists()


def test_missing_parallel_provenance_cannot_leave_stale_serial_identity(tmp_path):
    from fescout.parallel import _collect_engine_provenance
    (tmp_path / 'engine.json').write_text('{"mode":"old serial run"}')
    _collect_engine_provenance(tmp_path, 2)
    assert not (tmp_path / 'engine.json').exists()
