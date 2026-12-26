import json
import os
import socket
import subprocess
import sys
from collections import Counter
from importlib.util import find_spec
from pathlib import Path

import pytest

from fabricready import presets
from fabricready.records import Run

pytestmark = pytest.mark.skipif(find_spec("torch") is None, reason="needs torch")
WORKER = Path(__file__).with_name("process_group_worker.py")


def start(tmp_path: Path, *options: str, **last_process: str) -> list[subprocess.Popen]:
    """`check` in four processes on two hosts. `last_process` goes into the last one's env."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    topo = presets.build("small", nodes=2, gpus_per_node=2)
    for link in topo.links.values():
        link.bandwidth_gbps = 0.001  # slow enough for any host to reach
    # Some CI hosts have a real mlx5_0.
    topo.nic_devices = {nic: f"absent_{i}" for i, nic in enumerate(topo.nic_devices)}
    (tmp_path / "topology.yaml").write_text(topo.to_yaml(), encoding="utf-8")
    args = ["check", "-t", str(tmp_path / "topology.yaml"), "--json", str(tmp_path / "report.json")]
    args += ["--repeats", "5", *options]
    procs = []
    # Local ranks run backwards, so process ranks differ from topology ranks.
    for rank, (host, local) in enumerate([("a", 1), ("a", 0), ("b", 1), ("b", 0)]):
        env = os.environ | {
            "MASTER_ADDR": "127.0.0.1",
            "MASTER_PORT": str(port),
            "WORLD_SIZE": "4",
            "RANK": str(rank),
            "LOCAL_RANK": str(local),
            "TEST_HOST": host,
        }
        procs.append(
            subprocess.Popen(
                [sys.executable, str(WORKER), *args],
                env=env | last_process if rank == 3 else env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        )
    return procs


def finish(procs: list[subprocess.Popen]) -> tuple[list[str], list[str]]:
    try:
        out = [p.communicate(timeout=100) for p in procs]
    finally:
        for p in procs:
            p.kill()
    return [o for o, _ in out], [e for _, e in out]


def test_check_runs_across_processes(tmp_path) -> None:
    procs = start(tmp_path, "--max-seconds", "2", "--save", str(tmp_path / "run.json"))
    logs, errors = finish(procs)
    # The host has no NICs at the expected rate, so the static check fails the run,
    # and only the first process says so in its exit code.
    assert [p.returncode for p in procs] == [1, 0, 0, 0], "\n".join(errors)
    assert logs[0].startswith("FAIL") and logs[1:] == ["", "", ""]
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["verdict"] == "fail" and len(report["static_check"]) == 4

    records = Run.load(tmp_path / "run.json").records
    samples = Counter((r.stage, r.size_bytes, r.pair) for r in records if r.op == "pair")
    # Follow-up batches ran, and a pair that is in several of their rounds kept all samples.
    assert max(stage for stage, _, _ in samples) == report["follow_up_batches"] >= 1
    assert all(n % 5 == 0 for n in samples.values())
    assert all(n == 5 for (stage, _, _), n in samples.items() if stage == 0)
    assert {pair for _, _, pair in samples} == {(0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2)}
    assert Counter(r.op for r in records if r.pair is None) == {"allreduce": 2, "alltoall": 2}
    assert all(r.time_us > 0 for r in records)


def test_a_rank_that_stalls_and_dies_leaves_no_report(tmp_path) -> None:
    (tmp_path / "report.json").write_text('{"verdict": "pass"}')  # of an earlier run
    procs = start(tmp_path, TEST_DIE_AT="20")
    _, errors = finish(procs)
    assert all(p.returncode for p in procs), "\n".join(errors)
    assert not (tmp_path / "report.json").exists()
    assert any("stuck for 1.5 s in" in e for e in errors[:3])
