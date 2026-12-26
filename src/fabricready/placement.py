"""Which process sits on which GPU of the topology."""

from __future__ import annotations

from collections.abc import Sequence

from fabricready.topology import Topology


class PlacementError(ValueError):
    pass


def match_processes(topo: Topology, places: Sequence[tuple[str, int]]) -> list[int]:
    """For each topology rank, the process rank that runs on that GPU.

    `places[p]` is (hostname, local rank) of process p. Nodes are matched through the
    `hosts` map of the topology file. Without one, the first host seen in process order
    is taken as the first node, the next as the second, and so on.
    """
    if len(places) != topo.world_size:
        raise PlacementError(
            f"the job has {len(places)} processes, the topology has {topo.world_size} GPUs"
        )
    seen = list(dict.fromkeys(host for host, _ in places))
    if topo.hosts:
        node_of = {host: node for node, host in topo.hosts.items()}
        unknown = [h for h in seen if h not in node_of]
        if unknown:
            raise PlacementError(f"hosts {unknown} are not in the topology's hosts map")
    else:
        if len(seen) != len(topo.nodes):
            raise PlacementError(
                f"the job runs on {len(seen)} hosts, the topology has {len(topo.nodes)} nodes"
            )
        node_of = dict(zip(seen, topo.nodes, strict=True))
    process_at = {(node_of[host], local): p for p, (host, local) in enumerate(places)}
    order: list[int] = []
    for name in topo.ranks:
        gpu = topo.gpus[name]
        if (gpu.node, gpu.index) not in process_at:
            raise PlacementError(f"no process runs on {name}")
        order.append(process_at[gpu.node, gpu.index])
    return order
