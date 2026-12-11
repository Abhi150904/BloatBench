from typer.testing import CliRunner

from bloatbench import config
from bloatbench.cache import Cache
from bloatbench.cli import app

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0 and result.output.strip() == "0.1.0"


def test_report(tmp_path, monkeypatch):
    db = str(tmp_path / "db.sqlite")
    monkeypatch.setattr(config, "DB_PATH", db)
    assert "No runs yet." in runner.invoke(app, ["report"]).output

    cache = Cache(db)
    cache.add_scores(
        cache.add_run("email-validator", "python", "fake", "m", 2, 10, 0, True), {"bloat": 5}
    )
    out = runner.invoke(app, ["report"]).output
    assert "email-validator/python" in out and "pass" in out and "bloat=5" in out


def test_run_is_a_stub():
    result = runner.invoke(app, ["run", "tasks/email-validator/python", "--agent", "x {prompt}"])
    assert result.exit_code == 1 and "email-validator" in result.output
