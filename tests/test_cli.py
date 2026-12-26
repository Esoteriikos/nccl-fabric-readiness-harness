import json
import sys

import pytest
from click.testing import CliRunner

from fabric_model import FabricModel, Fault
from fabricready.cli import main
from fabricready.placement import PlacementError
from fabricready.records import Run
from fabricready.runner import run
from trials import fabric


def _record(path, faults: list[Fault], seed: int = 0, inventory: list[str] | None = None) -> str:
    topo, schedule = fabric("rail-optimised", 4, 4, 20)
    records = run(schedule, FabricModel(topo, faults, seed))
    Run(topo.to_dict(), records, schedule.describe(), {}, inventory or [], 1.0).save(path)
    return str(path)


def _analyse(*args: str):
    return CliRunner().invoke(main, ["analyse", *args])


def test_healthy_run_passes(tmp_path) -> None:
    result = _analyse(_record(tmp_path / "run.json", []))
    assert result.exit_code == 0, result.output
    assert result.output.startswith("PASS  rail-optimised-4x4")
    assert "same-leaf 64 MiB" in result.output


def test_faulty_run_fails_and_names_the_link(tmp_path) -> None:
    path = _record(tmp_path / "run.json", [Fault("degraded", "n1-nic2--leaf2", 0.5)])
    out = tmp_path / "report.json"
    result = _analyse(path, "--json", str(out))
    assert result.exit_code == 1
    assert "Suspect (low bandwidth):" in result.output
    report = json.loads(out.read_text())
    assert report["verdict"] == "fail"
    assert "n1-nic2--leaf2" in report["suspects"][0]["components"]
    assert report["evidence"]["slow_pairs"][0]["slowdown"] > 0.5


def test_static_problem_alone_fails_the_run(tmp_path) -> None:
    path = _record(tmp_path / "run.json", [], inventory=["n0-nic0: port mlx5_0:1 is DOWN"])
    result = _analyse(path)
    assert result.exit_code == 1
    assert "mlx5_0:1 is DOWN" in result.output
    assert "Suspect" not in result.output


def test_baseline_run_is_used(tmp_path) -> None:
    slow = [Fault("degraded", f"n{n}-nic{g}--leaf{g}", 0.8) for n in range(4) for g in range(4)]
    healthy, now = _record(tmp_path / "a.json", []), _record(tmp_path / "b.json", slow, seed=1)
    assert _analyse(now).exit_code == 0
    result = _analyse(now, "--baseline", healthy)
    assert result.exit_code == 1
    assert "slower than the baseline" in result.output


def test_check_outside_torchrun_says_how_to_start_it(monkeypatch) -> None:
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    result = CliRunner().invoke(main, ["check", "-t", "small"])
    assert result.exit_code == 2
    assert "torchrun" in result.output


@pytest.mark.parametrize("spec", ["nowhere.yaml", "small:axb", "small:1x2x3"])
def test_bad_topology_is_a_usage_error(monkeypatch, spec: str) -> None:
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setitem(sys.modules, "fabricready.nccl", type("m", (), {"NcclTimer": None}))
    result = CliRunner().invoke(main, ["check", "-t", spec])
    assert result.exit_code == 2, result.output


def test_job_that_does_not_fit_cannot_run_and_leaves_no_old_report(monkeypatch, tmp_path) -> None:
    def refuse(topo) -> None:
        raise PlacementError("the job has 2 processes, the topology has 8 GPUs")

    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("RANK", "0")
    module = type("module", (), {"NcclTimer": staticmethod(refuse)})
    monkeypatch.setitem(sys.modules, "fabricready.nccl", module)
    old = tmp_path / "report.json"
    old.write_text('{"verdict": "pass"}')
    result = CliRunner().invoke(main, ["check", "-t", "small", "--json", str(old)])
    assert result.exit_code == 2
    assert "2 processes" in result.output
    assert not old.exists()


def test_a_file_that_is_not_a_run_cannot_be_analysed(tmp_path) -> None:
    path = tmp_path / "x.json"
    path.write_text("{}")
    assert _analyse(str(path)).exit_code == 2
