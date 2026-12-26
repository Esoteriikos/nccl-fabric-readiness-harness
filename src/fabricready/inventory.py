"""The static check: is every NIC port active at the expected rate?

Reads what `ibstat` reads, from /sys/class/infiniband, which covers InfiniBand and
RoCE NICs alike.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from fabricready.topology import Topology

SYSFS = Path("/sys/class/infiniband")
RATE_SLACK = 0.99  # rates are printed rounded


@dataclass(frozen=True)
class Port:
    state: str  # "ACTIVE", "DOWN", "INIT", ...
    rate_gbit: float


def read_ports(root: Path = SYSFS) -> dict[str, Port]:
    """Every port on this host, keyed `device:port` (`mlx5_0:1`)."""
    ports: dict[str, Port] = {}
    if not root.is_dir():
        return ports
    for port_dir in sorted(root.glob("*/ports/*")):
        try:
            state = (port_dir / "state").read_text().strip()  # "4: ACTIVE"
            rate = (port_dir / "rate").read_text().strip()  # "400 Gb/sec (4X NDR)"
        except OSError:
            continue
        found = re.match(r"[\d.]+", rate)
        name = f"{port_dir.parent.parent.name}:{port_dir.name}"
        ports[name] = Port(state.split(":")[-1].strip(), float(found[0]) if found else 0.0)
    return ports


def check_node(topo: Topology, node: str, ports: dict[str, Port]) -> list[str]:
    """Problems with one node's NICs, compared with the topology file."""
    problems: list[str] = []
    for gpu in topo.gpus.values():
        device = topo.nic_devices.get(gpu.nic)
        if gpu.node != node or device is None:
            continue
        key = device if ":" in device else f"{device}:1"
        want = sum(
            lk.bandwidth_gbps * 8
            for lk in topo.links_at(gpu.nic, only_up=False)
            if lk.link_class == "nic-leaf"
        )
        port = ports.get(key)
        if port is None:
            problems.append(f"{gpu.nic}: device {key} not found")
        elif port.state != "ACTIVE":
            problems.append(f"{gpu.nic}: port {key} is {port.state}")
        elif port.rate_gbit < want * RATE_SLACK:
            problems.append(
                f"{gpu.nic}: port {key} runs at {port.rate_gbit:g} Gb/s, expected {want:g} Gb/s"
            )
    return problems
