from pathlib import Path

import pytest

from fabricready import presets
from fabricready.inventory import check_node, read_ports
from fabricready.placement import PlacementError, match_processes


def test_hosts_are_matched_by_name_whatever_the_process_order() -> None:
    topo = presets.small(nodes=2, gpus_per_node=2)
    topo.hosts = {"n0": "alpha", "n1": "beta"}
    places = [("beta", 0), ("beta", 1), ("alpha", 0), ("alpha", 1)]
    assert match_processes(topo, places) == [2, 3, 0, 1]


def test_hosts_without_a_map_follow_process_order() -> None:
    topo = presets.small(nodes=2, gpus_per_node=2)
    assert match_processes(topo, [("b", 0), ("b", 1), ("a", 0), ("a", 1)]) == [0, 1, 2, 3]


@pytest.mark.parametrize(
    "places",
    [
        [("a", 0), ("a", 1)],
        [("a", 0), ("a", 1), ("b", 0), ("b", 0)],
        [("a", 0), ("a", 1), ("b", 0), ("c", 0)],
    ],
)
def test_a_job_that_does_not_fit_the_topology_is_refused(places) -> None:
    with pytest.raises(PlacementError):
        match_processes(presets.small(nodes=2, gpus_per_node=2), places)


def _port(root: Path, device: str, state: str, rate: str) -> None:
    d = root / device / "ports" / "1"
    d.mkdir(parents=True)
    (d / "state").write_text(state + "\n")
    (d / "rate").write_text(rate + "\n")


def test_inventory_reports_down_slow_and_missing_ports(tmp_path) -> None:
    _port(tmp_path, "mlx5_0", "4: ACTIVE", "400 Gb/sec (4X NDR)")
    _port(tmp_path, "mlx5_1", "1: DOWN", "10 Gb/sec (4X SDR)")
    _port(tmp_path, "mlx5_2", "4: ACTIVE", "200 Gb/sec (4X HDR)")
    problems = check_node(presets.small(), "n0", read_ports(tmp_path))
    assert problems == [
        "n0-nic1: port mlx5_1:1 is DOWN",
        "n0-nic2: port mlx5_2:1 runs at 200 Gb/s, expected 400 Gb/s",
        "n0-nic3: device mlx5_3:1 not found",
    ]
