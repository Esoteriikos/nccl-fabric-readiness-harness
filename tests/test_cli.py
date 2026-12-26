from click.testing import CliRunner

from fabricready.cli import main


def test_version_runs() -> None:
    result = CliRunner().invoke(main, ["version"])
    assert result.exit_code == 0
    assert result.output.strip() == "0.1.0"
