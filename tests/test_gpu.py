import json
import shutil
import subprocess
import sys

import pytest


@pytest.mark.gpu
@pytest.mark.skipif(shutil.which("nvidia-smi") is None, reason="needs NVIDIA GPUs")
def test_check_on_local_gpus(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    n = torch.cuda.device_count()
    topo = tmp_path / "node.yaml"
    make = ["topology", "small", "--nodes", "1", "--gpus-per-node", str(n), "-o", str(topo)]
    subprocess.run([sys.executable, "-m", "fabricready", *make], check=True)
    # Drop the NIC names: this test covers NVLink between the GPUs of one host.
    topo.write_text(topo.read_text().split("nic_devices:")[0])
    launch = ["-m", "torch.distributed.run", "--standalone", f"--nproc-per-node={n}"]
    check = ["-m", "fabricready", "check", "-t", str(topo), "--repeats", "10"]
    out = tmp_path / "report.json"
    done = subprocess.run(
        [sys.executable, *launch, *check, "--json", str(out)], timeout=300, capture_output=True
    )
    assert out.exists(), done.stderr.decode()
    report = json.loads(out.read_text())
    assert report["environment"]["world_size"] == n
    assert all(v > 0 for v in report["median_bus_bandwidth_gbps"].values())
