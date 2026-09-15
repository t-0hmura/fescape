"""PBS may use an ASCII locale; scientific reports and user CV names are UTF-8."""
import os
import subprocess
import sys


def test_unicode_report_and_config_under_ascii_locale(tmp_path):
    report = tmp_path / 'report.md'
    config = tmp_path / 'system.yaml'
    config.write_text('topology: missing.parm7\nreactant: r.rst7\nproduct: p.rst7\n'
                      'engine: {mode: mm, mlip: mm}\ncvs:\n'
                      '  - {kind: distance, atoms: [[0, 1]], name: 切断距離}\n', encoding='utf-8')
    code = (
        'from fescout.render import atomic_write_text\n'
        'from fescout.config import load_config\n'
        f'atomic_write_text({str(report)!r}, "PMF \\u00b1 uncertainty; R\\u2192P")\n'
        f'cfg=load_config({str(config)!r})\n'
        'assert cfg["cvs"][0]["name"] == "\\u5207\\u65ad\\u8ddd\\u96e2"\n')
    env = dict(os.environ, LC_ALL='C', LANG='C', PYTHONUTF8='0', PYTHONCOERCECLOCALE='0')
    result = subprocess.run([sys.executable, '-c', code], env=env, capture_output=True)
    assert result.returncode == 0, result.stderr.decode('utf-8', errors='replace')
    assert report.read_text(encoding='utf-8') == 'PMF ± uncertainty; R→P'
