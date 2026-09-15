import yaml
from click.testing import CliRunner

from fescout.cli import main
from fescout.config import load_config


def test_version():
    r = CliRunner().invoke(main, ["version"])
    assert r.exit_code == 0
    assert "fescout" in r.output


def test_string_help_exposes_scheduler_phases():
    r = CliRunner().invoke(main, ["string", "--help"])
    assert r.exit_code == 0, r.output
    assert "--phase [full|prepare|window|collect]" in r.output
    assert "--window INTEGER" in r.output


def test_init_writes_template(tmp_path):
    out = tmp_path / "system.yaml"
    r = CliRunner().invoke(main, ["init", "-o", str(out)])
    assert r.exit_code == 0, r.output
    assert out.exists()
    txt = out.read_text()
    assert "cvs:" in txt and "ml_region:" in txt


def test_init_refuses_to_clobber_existing(tmp_path):
    out = tmp_path / "system.yaml"
    out.write_text("my: customized config\n")
    r = CliRunner().invoke(main, ["init", "-o", str(out)])
    assert r.exit_code != 0                                  # refuses without --force
    assert out.read_text() == "my: customized config\n"     # untouched
    r2 = CliRunner().invoke(main, ["init", "-o", str(out), "--force"])
    assert r2.exit_code == 0, r2.output
    assert "cvs:" in out.read_text()                         # overwritten with --force


def test_template_is_valid_yaml():
    from fescout.cli import TEMPLATE
    doc = yaml.safe_load(TEMPLATE)
    # the template advertises every required key, so users can fill values in place
    for key in ("topology", "reactant", "product", "ml_region", "cvs"):
        assert key in doc
    assert doc["engine"]["timestep_fs"] == 0.5
    assert doc["swarm"]["initialize_method"] == "steered_md"
    assert doc["swarm"]["seed_max_spacing_fraction"] == 0.5
    assert doc["fes"]["decorrelate"] is True
    assert doc["fes"]["min_neighbor_overlap"] == 0.03
    assert doc["fes"]["require_internal_maximum"] is True


def test_template_loads_after_filling_ml_region(tmp_path):
    # the bare template has an empty ml_region; once filled it must pass load_config
    from fescout.cli import TEMPLATE
    doc = yaml.safe_load(TEMPLATE)
    doc["ml_region"] = [0, 1, 2]
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump(doc))
    cfg = load_config(str(p))
    assert cfg["smwst"]["n_images"] >= 2
    assert cfg["md"]["release"]["ps"] > 0


def test_status_command_reports_all_pending(tmp_path):
    p = tmp_path / "system.yaml"
    p.write_text(yaml.safe_dump({
        "topology": "system.prmtop", "reactant": "r.rst7", "product": "p.rst7",
        "ml_region": [0, 1], "cvs": [{"kind": "distance", "atoms": [[0, 1]]}],
    }))
    r = CliRunner().invoke(main, ["status", "-c", str(p), "-w", str(tmp_path)])
    assert r.exit_code == 0, r.output
    for stage in ("minimize", "equilibrate", "release", "string (swarm)", "umbrella", "committor"):
        assert f"[ ] {stage}" in r.output
