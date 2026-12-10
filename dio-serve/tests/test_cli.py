"""Tests for the `dio --version` flag and `dio check-config` command (issue #30)."""

from typer.testing import CliRunner

from dio import __version__
from dio.cli import app

runner = CliRunner()

VALID_YAML = """\
backends:
  - id: local-gpu
    url: http://localhost:8000
    tier: large
    models: [meta-llama/Llama-3.2-3B-Instruct]

scheduler:
  strategy: nlms
"""


def test_version_flag_prints_package_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_version_flag_matches_version_command():
    flag = runner.invoke(app, ["--version"])
    command = runner.invoke(app, ["version"])
    assert command.exit_code == 0
    assert flag.output.strip() == command.output.strip()


def _flat(result):
    """Output with Rich's line wrapping collapsed, so asserts do not depend on terminal width."""
    return " ".join(result.output.split())


def test_check_config_valid_file(tmp_path):
    cfg = tmp_path / "dio.yaml"
    cfg.write_text(VALID_YAML, encoding="utf-8")
    result = runner.invoke(app, ["check-config", str(cfg)])
    assert result.exit_code == 0
    assert "Config OK" in _flat(result)
    assert "1 backend(s)" in _flat(result)


def test_check_config_missing_file(tmp_path):
    result = runner.invoke(app, ["check-config", str(tmp_path / "nope.yaml")])
    assert result.exit_code != 0
    assert "not found" in _flat(result).lower()


def test_check_config_unusable_config(tmp_path):
    cfg = tmp_path / "dio.yaml"
    cfg.write_text("backends: just-a-string\n", encoding="utf-8")
    result = runner.invoke(app, ["check-config", str(cfg)])
    assert result.exit_code != 0
    assert "Invalid config" in _flat(result)


def test_check_config_top_level_not_a_mapping(tmp_path):
    cfg = tmp_path / "dio.yaml"
    cfg.write_text("- one\n- two\n", encoding="utf-8")
    result = runner.invoke(app, ["check-config", str(cfg)])
    assert result.exit_code != 0
    assert "Invalid config" in _flat(result)


def test_check_config_malformed_yaml(tmp_path):
    cfg = tmp_path / "dio.yaml"
    cfg.write_text("backends: [unclosed\n  bad indent\n", encoding="utf-8")
    result = runner.invoke(app, ["check-config", str(cfg)])
    assert result.exit_code != 0
    assert result.output.strip() != ""


def test_backend_shorthand():
    from dio.cli import _parse_backends

    got = _parse_backends(
        ["8000", "gpu-host:8001", "b=localhost:11434", "https://x.example/v1;tier=large"], [], []
    )
    assert [b.base_url for b in got[:3]] == [
        "http://127.0.0.1:8000",
        "http://gpu-host:8001",
        "http://localhost:11434",
    ]
    assert got[2].id == "b"
    assert got[3].tier == "large"


def test_command_line_flags_override_the_config_file(tmp_path, monkeypatch):
    from dio.gateway import DIOGateway

    seen = {}
    monkeypatch.setattr(DIOGateway, "run", lambda self, *a, **k: seen.update(cfg=self.config))
    cfg = tmp_path / "dio.yaml"
    cfg.write_text(VALID_YAML + "admission:\n  slo_ms: 1234\n", encoding="utf-8")

    assert runner.invoke(app, ["serve", "-c", str(cfg)]).exit_code == 0
    assert seen["cfg"].slo_ms == 1234

    result = runner.invoke(app, ["serve", "-c", str(cfg), "--admission-mode", "conformal"])
    assert result.exit_code == 0
    assert seen["cfg"].admission_mode == "conformal"
    assert seen["cfg"].slo_ms == 1234  # untouched flags keep the file's value


def test_serve_without_engines_explains_what_to_do(tmp_path, monkeypatch):
    import dio.cli

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("dio.config_file.discover_config", lambda: None)
    monkeypatch.setattr(dio.cli, "_detect_backends", lambda: ([], {}))
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 1
    assert "dio serve -b" in _flat(result)


def test_serve_does_not_shed_until_asked(monkeypatch):
    from dio.gateway import DIOGateway

    seen = {}
    monkeypatch.setattr("dio.config_file.discover_config", lambda: None)
    monkeypatch.setattr(DIOGateway, "run", lambda self, *a, **k: seen.update(cfg=self.config))
    for name in ("DIO_SLO_MS", "DIO_ADMISSION_MODE"):
        monkeypatch.delenv(name, raising=False)

    assert runner.invoke(app, ["serve", "-b", "11434"]).exit_code == 0
    assert seen["cfg"].admission_mode == "rank_only"
    assert runner.invoke(app, ["serve", "-b", "11434", "--slo-ms", "9000"]).exit_code == 0
    assert (seen["cfg"].admission_mode, seen["cfg"].slo_ms) == ("empirical", 9000)
    monkeypatch.setenv("DIO_ADMISSION_MODE", "conformal")
    assert runner.invoke(app, ["serve", "-b", "11434"]).exit_code == 0
    assert seen["cfg"].admission_mode == "conformal"
