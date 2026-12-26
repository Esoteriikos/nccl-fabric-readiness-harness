"""Topology presets for common GPU fabric layouts.

Numbers are nominal link rates in GB/s (bytes), taken from public documents:

- NVIDIA DGX H100: 8 GPUs, 8 ConnectX-7 NICs at 400 Gb/s (50 GB/s) each, one
  NIC per GPU, NVLink 4 with 900 GB/s total bidirectional per GPU (450 GB/s
  each way), PCIe Gen5 x16 at 64 GB/s each way. NVIDIA DGX H100 System User
  Guide and DGX SuperPOD Reference Architecture (DGX H100), 2023.
- Rail-optimised: NIC i of every node connects to leaf switch i ("rail i"),
  leaves connect through spines. 32 nodes per scalable unit. DGX SuperPOD RA;
  Wang et al., "How to Build Low-cost Networks for Large Language Models
  (without Sacrificing Performance)?", arXiv:2307.12169, 2023.
- Rail-only: the same rails with no spine layer; cross-rail traffic goes over
  NVLink inside the node to the GPU on the destination rail. Wang et al. 2023.
- Fat-tree (two-tier Clos): all NICs of a node connect to the node's leaf,
  leaves connect to spines with no oversubscription. Al-Fares, Loukissas and
  Vahdat, "A Scalable, Commodity Data Center Network Architecture", SIGCOMM
  2008.
"""

from __future__ import annotations

from collections.abc import Callable

from fabricready.topology import Gpu, Link, Switch, Topology

NIC_GBPS = 50.0  # 400 Gb/s
NVLINK_GBPS = 450.0  # per direction per GPU, NVLink 4
PCIE_GBPS = 64.0  # Gen5 x16 per direction
# Latencies are order-of-magnitude values, not taken from the documents above.
# The analysis never reads them; it compares measured times with each other.
NIC_LAT_US = 1.0
SPINE_LAT_US = 0.5
NVLINK_LAT_US = 0.5
PCIE_LAT_US = 0.5

REFERENCES = {
    "dgx-h100": "NVIDIA DGX H100 System User Guide; DGX SuperPOD Reference Architecture, 2023",
    "rail": "Wang et al., arXiv:2307.12169, 2023 (rail-optimised and rail-only networks)",
    "fat-tree": "Al-Fares, Loukissas, Vahdat, SIGCOMM 2008 (fat-tree / two-tier Clos)",
}


def _node_internals(
    topo_gpus: dict[str, Gpu],
    nics: set[str],
    switches: dict[str, Switch],
    links: dict[str, Link],
    node: int,
    gpus_per_node: int,
) -> None:
    """GPUs, one NIC per GPU, an NVSwitch and PCIe links for one node."""
    nvs = f"n{node}-nvswitch"
    switches[nvs] = Switch(nvs, "nvswitch")
    for g in range(gpus_per_node):
        gpu = f"n{node}-gpu{g}"
        nic = f"n{node}-nic{g}"
        topo_gpus[gpu] = Gpu(gpu, f"n{node}", g, nic)
        nics.add(nic)
        links[f"{gpu}--{nvs}"] = Link(
            f"{gpu}--{nvs}", gpu, nvs, "nvlink", NVLINK_GBPS, NVLINK_LAT_US
        )
        links[f"{gpu}--{nic}"] = Link(f"{gpu}--{nic}", gpu, nic, "pcie", PCIE_GBPS, PCIE_LAT_US)


def _spine_layer(
    switches: dict[str, Switch],
    links: dict[str, Link],
    leaves: list[str],
    downlinks_per_leaf: int,
    spines: int,
    oversubscription: float,
) -> None:
    """Connect every leaf to every spine; uplinks per leaf = downlinks / oversubscription."""
    uplinks = max(spines, int(round(downlinks_per_leaf / oversubscription)))
    for s in range(spines):
        switches[f"spine{s}"] = Switch(f"spine{s}", "spine")
    for leaf in leaves:
        for u in range(uplinks):
            spine = f"spine{u % spines}"
            name = f"{leaf}--{spine}-{u // spines}"
            links[name] = Link(name, leaf, spine, "leaf-spine", NIC_GBPS, SPINE_LAT_US)


def rail_optimised(
    nodes: int = 8, gpus_per_node: int = 8, spines: int = 4, oversubscription: float = 1.0
) -> Topology:
    """NIC i of every node on leaf i; leaves joined through spines."""
    gpus: dict[str, Gpu] = {}
    nics: set[str] = set()
    switches: dict[str, Switch] = {}
    links: dict[str, Link] = {}
    for g in range(gpus_per_node):
        switches[f"leaf{g}"] = Switch(f"leaf{g}", "leaf", rail=g)
    for n in range(nodes):
        _node_internals(gpus, nics, switches, links, n, gpus_per_node)
        for g in range(gpus_per_node):
            nic, leaf = f"n{n}-nic{g}", f"leaf{g}"
            links[f"{nic}--{leaf}"] = Link(
                f"{nic}--{leaf}", nic, leaf, "nic-leaf", NIC_GBPS, NIC_LAT_US
            )
    leaves = [f"leaf{g}" for g in range(gpus_per_node)]
    if nodes > 1:
        _spine_layer(switches, links, leaves, nodes, spines, oversubscription)
    return Topology(
        name=f"rail-optimised-{nodes}x{gpus_per_node}",
        gpus=gpus,
        nics=nics,
        switches=switches,
        links=links,
        nic_devices={g.nic: f"mlx5_{g.index}" for g in gpus.values()},
        description=(
            f"{nodes} nodes x {gpus_per_node} GPUs, one NIC per GPU, NIC i on leaf i (rail i),"
            f" {spines} spines, {oversubscription:g}:1 oversubscription"
        ),
        references=[REFERENCES["dgx-h100"], REFERENCES["rail"]],
    )


def rail_only(nodes: int = 8, gpus_per_node: int = 8) -> Topology:
    """Rails with no spine; cross-rail traffic crosses NVLink inside the node."""
    topo = rail_optimised(nodes, gpus_per_node, spines=1)
    for name in [n for n, lk in topo.links.items() if lk.link_class == "leaf-spine"]:
        del topo.links[name]
    for name in [n for n, s in topo.switches.items() if s.tier == "spine"]:
        del topo.switches[name]
    topo.rebuild_adjacency()
    topo.name = f"rail-only-{nodes}x{gpus_per_node}"
    topo.description = (
        f"{nodes} nodes x {gpus_per_node} GPUs, NIC i on leaf i, no spines;"
        " cross-rail traffic goes over NVLink to the GPU on the destination rail"
    )
    topo.references = [REFERENCES["rail"]]
    return topo


def fat_tree(
    nodes: int = 8,
    gpus_per_node: int = 8,
    nodes_per_leaf: int = 2,
    spines: int = 4,
    oversubscription: float = 1.0,
) -> Topology:
    """All NICs of a node on the node's leaf; leaves joined through spines."""
    gpus: dict[str, Gpu] = {}
    nics: set[str] = set()
    switches: dict[str, Switch] = {}
    links: dict[str, Link] = {}
    n_leaves = (nodes + nodes_per_leaf - 1) // nodes_per_leaf
    for leaf in range(n_leaves):
        switches[f"leaf{leaf}"] = Switch(f"leaf{leaf}", "leaf")
    for n in range(nodes):
        _node_internals(gpus, nics, switches, links, n, gpus_per_node)
        leaf = f"leaf{n // nodes_per_leaf}"
        for g in range(gpus_per_node):
            nic = f"n{n}-nic{g}"
            links[f"{nic}--{leaf}"] = Link(
                f"{nic}--{leaf}", nic, leaf, "nic-leaf", NIC_GBPS, NIC_LAT_US
            )
    leaves = [f"leaf{i}" for i in range(n_leaves)]
    if n_leaves > 1:
        _spine_layer(
            switches, links, leaves, nodes_per_leaf * gpus_per_node, spines, oversubscription
        )
    return Topology(
        name=f"fat-tree-{nodes}x{gpus_per_node}",
        gpus=gpus,
        nics=nics,
        switches=switches,
        links=links,
        nic_devices={g.nic: f"mlx5_{g.index}" for g in gpus.values()},
        description=(
            f"{nodes} nodes x {gpus_per_node} GPUs, {nodes_per_leaf} nodes per leaf,"
            f" {spines} spines, {oversubscription:g}:1 oversubscription"
        ),
        references=[REFERENCES["fat-tree"], REFERENCES["dgx-h100"]],
    )


def small(nodes: int = 2, gpus_per_node: int = 4) -> Topology:
    """Two nodes of four GPUs on a single leaf, for tests and quick runs."""
    topo = fat_tree(nodes, gpus_per_node, nodes_per_leaf=nodes, spines=1)
    topo.name = f"small-{nodes}x{gpus_per_node}"
    topo.description = f"{nodes} nodes x {gpus_per_node} GPUs on one leaf switch"
    return topo


PRESETS: dict[str, Callable[..., Topology]] = {
    "small": small,
    "fat-tree": fat_tree,
    "rail-optimised": rail_optimised,
    "rail-only": rail_only,
}


def build(name: str, **kwargs: int | float) -> Topology:
    try:
        factory = PRESETS[name]
    except KeyError:
        raise KeyError(f"unknown preset {name!r}; choose from {sorted(PRESETS)}") from None
    return factory(**kwargs)
