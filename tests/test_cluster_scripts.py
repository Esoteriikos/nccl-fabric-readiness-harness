"""The cluster scripts, run against stand-ins for Slurm, nccl-tests and torchrun."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from fabric_model import FabricModel, Fault
from fabricready import presets
from fabricready.records import Run
from fabricready.runner import run
from fabricready.schedule import fixed_schedule

ROOT = Path(__file__).parents[1]
STUBS = {
    "scontrol": "echo host-a; echo host-b",
    # Drops srun's own options and runs the command once.
    "srun": 'while [[ $1 == --* ]]; do shift; done; exec "$@"',
    "nvidia-smi": "echo Example GPU",
    "all_reduce_perf": 'echo "# Avg bus bandwidth    : $BANDWIDTH"',
    # Analyses a recorded run in place of a new one.
    "torchrun": """
while [[ $1 != --json ]]; do shift; done
exec python -m fabricready analyse "$RECORDED" --json "$2"
""",
}


@pytest.mark.skipif(sys.platform == "win32", reason="the scripts are for Linux clusters")
def test_a_row_is_measured_and_printed(tmp_path) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in STUBS.items():
        stub = bin_dir / name
        stub.write_text(f"#!/usr/bin/env bash\n{body}\n")
        stub.chmod(0o755)
    topo = presets.build("rail-optimised", nodes=4, gpus_per_node=4)
    (tmp_path / "fabric.yaml").write_text(topo.to_yaml())
    schedule = fixed_schedule(topo, 10)
    shutil.copytree(ROOT / "scripts", tmp_path / "scripts")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    subprocess.run([*git, "commit", "-q", "--allow-empty", "-m", "x"], cwd=tmp_path, check=True)

    rows = {"healthy": ([], "100.0"), "nic": ([Fault("degraded", "n1-nic2--leaf2", 0.5)], "52.0")}
    path = [bin_dir, Path(sys.executable).parent, os.environ["PATH"]]
    for name, (faults, gbps) in rows.items():
        recorded = tmp_path / f"{name}.json"
        records = run(schedule, FabricModel(topo, faults, seed=1))
        Run(topo.to_dict(), records, schedule.describe(), {}, [], 9.0).save(recorded)
        env = os.environ | {
            "PATH": os.pathsep.join(map(str, path)),
            "SLURM_JOB_ID": "1",
            "SLURM_JOB_NODELIST": "host-[a-b]",
            "RUNS": "2",
            "BANDWIDTH": gbps,
            "RECORDED": str(recorded),
        }
        script = ["bash", "scripts/cluster-row.sh", name, "fabric.yaml"]
        subprocess.run(script, cwd=tmp_path, env=env, check=True)

    table = [sys.executable, "scripts/cluster_table.py"]
    table += ["results/cluster/healthy", "results/cluster/nic=n1-nic2"]
    out = subprocess.run(table, cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    _, _, healthy, nic = out.splitlines()
    assert "| 0 of 2 |  | 9.0 s | 4 nodes of 4 Example GPU |" in healthy
    assert "| 52.0 GB/s, -48% | 2 of 2 | 2 of 2 |" in nic
