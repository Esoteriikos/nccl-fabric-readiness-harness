"""Topology: nodes, GPUs, NICs, switches and links, loaded from YAML.

A topology is an undirected graph. Vertices are GPUs, NICs and switches; edges are
links with a class, a nominal bandwidth and a latency. Traffic takes a shortest path
by hop count and never passes through a third GPU. When several shortest paths exist
the fabric picks one and the endpoints do not know which.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LinkClass = str  # "nvlink", "pcie", "nic-leaf" or "leaf-spine"


@dataclass
class Link:
    name: str
    a: str
    b: str
    link_class: LinkClass
    bandwidth_gbps: float  # nominal, in GB/s (bytes), not Gbit/s
    latency_us: float
    up: bool = True  # set false in the file for a link known to be out of service

    def other(self, vertex: str) -> str:
        return self.b if vertex == self.a else self.a


@dataclass
class Gpu:
    name: str
    node: str
    index: int  # index within the node, which is the rail in rail-optimised layouts
    nic: str  # NIC this GPU's inter-node traffic leaves through


@dataclass
class Switch:
    name: str
    tier: str  # "leaf" | "spine"
    rail: int | None = None


@dataclass
class Topology:
    name: str
    gpus: dict[str, Gpu]
    nics: set[str]
    switches: dict[str, Switch]
    links: dict[str, Link]
    hosts: dict[str, str] = field(default_factory=dict)  # node -> hostname
    nic_devices: dict[str, str] = field(default_factory=dict)  # NIC -> mlx5_0, ...
    description: str = ""
    references: list[str] = field(default_factory=list)
    _adj: dict[str, list[Link]] = field(default_factory=dict, repr=False)
    _joined: dict[tuple[str, str], bool] = field(default_factory=dict, repr=False)
    _weights: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.rebuild_adjacency()

    def rebuild_adjacency(self) -> None:
        self._adj = {}
        self._joined = {}
        self._weights = {}
        for link in self.links.values():
            self._adj.setdefault(link.a, []).append(link)
            self._adj.setdefault(link.b, []).append(link)
        for v in list(self.gpus) + list(self.nics) + list(self.switches):
            self._adj.setdefault(v, [])

    # -- ranks ------------------------------------------------------------

    @property
    def nodes(self) -> list[str]:
        """Node names in the order the topology file declares them."""
        return list(dict.fromkeys(g.node for g in self.gpus.values()))

    @property
    def ranks(self) -> list[str]:
        """GPU names by node, then index. Rank i of a torchrun job is ranks[i]."""
        order = {node: i for i, node in enumerate(self.nodes)}
        return sorted(self.gpus, key=lambda g: (order[self.gpus[g].node], self.gpus[g].index))

    @property
    def world_size(self) -> int:
        return len(self.gpus)

    # -- paths ------------------------------------------------------------

    def links_at(self, vertex: str, *, only_up: bool = True) -> list[Link]:
        return [lk for lk in self._adj.get(vertex, []) if lk.up or not only_up]

    def same_node(self, a: str, b: str) -> bool:
        return self.gpus[a].node == self.gpus[b].node

    def leaf_of(self, gpu: str) -> str:
        nic = self.gpus[gpu].nic
        for lk in self.links_at(nic, only_up=False):
            if lk.link_class == "nic-leaf":
                return lk.other(nic)
        raise ValueError(f"{nic} has no link to a leaf switch")

    def pair_class(self, a: str, b: str) -> str | None:
        """Which kind of path joins two GPUs; pairs are only compared within a kind.

        "intra-node", "same-leaf" or "cross-leaf". None when the only route passes
        through a third GPU, which NCCL send/recv does not use.
        """
        if self.same_node(a, b):
            return "intra-node"
        leaves = (self.leaf_of(a), self.leaf_of(b))
        if leaves[0] == leaves[1]:
            return "same-leaf"
        if leaves not in self._joined:
            self._joined[leaves] = leaves[1] in self._count_paths(leaves[0], ("", ""))[0]
        return "cross-leaf" if self._joined[leaves] else None

    def exchange_weights(self, a: str, b: str) -> dict[str, float]:
        """Chance that an exchange between two GPUs crosses each component.

        The fabric picks one of the equal-cost shortest paths, for each direction, and the
        endpoints do not know which. `<leaf>:uplinks` stands for all spine-facing ports of
        a leaf together and `<node>:nics` for all NICs of a node.
        """
        key = (a, b) if a < b else (b, a)
        if key not in self._weights:
            # The two directions may take different routes.
            weights = {name: 1 - (1 - w) ** 2 for name, w in self.path_weights(a, b).items()}
            for gpu in key:
                weights[gpu] = 1.0
                if not self.same_node(a, b):
                    weights[f"{self.gpus[gpu].node}:nics"] = 1.0
            self._weights[key] = {name: round(w, 9) for name, w in weights.items()}
        return self._weights[key]

    def path_weights(self, src: str, dst: str) -> dict[str, float]:
        """The same for one direction, links, NICs and switches only."""
        up, n_up = self._count_paths(src, (src, dst))
        down, n_down = self._count_paths(dst, (src, dst))
        if dst not in up:
            return {}
        total, length = n_up[dst], up[dst]
        weights: dict[str, float] = {}
        for v in up:
            if v not in self.gpus and v in down and up[v] + down[v] == length:
                weights[v] = n_up[v] * n_down[v] / total
                for lk in self.links_at(v):
                    w = lk.other(v)
                    for near, far in ((v, w), (w, v)):
                        if near in up and far in down and up[near] + 1 + down[far] == length:
                            weights[lk.name] = n_up[near] * n_down[far] / total
                            if lk.link_class == "leaf-spine":
                                leaf = near if self.switches[near].tier == "leaf" else far
                                weights[f"{leaf}:uplinks"] = 1.0
        return weights

    def _count_paths(
        self, start: str, ends: tuple[str, str]
    ) -> tuple[dict[str, int], dict[str, int]]:
        """BFS distance and number of shortest paths from start, never through a third GPU."""
        dist, count = {start: 0}, {start: 1}
        queue = deque([start])
        while queue:
            v = queue.popleft()
            if v in self.gpus and v not in ends:
                continue
            for lk in self.links_at(v):
                w = lk.other(v)
                if w not in dist:
                    dist[w], count[w] = dist[v] + 1, 0
                    queue.append(w)
                if dist[w] == dist[v] + 1:
                    count[w] += count[v]
        return dist, count

    # -- serialisation -------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "references": list(self.references),
            "gpus": [
                {"name": g.name, "node": g.node, "index": g.index, "nic": g.nic}
                for g in self.gpus.values()
            ],
            "nics": sorted(self.nics),
            "switches": [
                {"name": s.name, "tier": s.tier, "rail": s.rail} for s in self.switches.values()
            ],
            "links": [
                {
                    "name": lk.name,
                    "a": lk.a,
                    "b": lk.b,
                    "class": lk.link_class,
                    "bandwidth_gbps": lk.bandwidth_gbps,
                    "latency_us": lk.latency_us,
                    "up": lk.up,
                }
                for lk in self.links.values()
            ],
            "hosts": dict(self.hosts),
            "nic_devices": dict(self.nic_devices),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Topology:
        gpus = {g["name"]: Gpu(g["name"], g["node"], int(g["index"]), g["nic"]) for g in d["gpus"]}
        switches = {
            s["name"]: Switch(s["name"], s["tier"], s.get("rail")) for s in d.get("switches", [])
        }
        links = {
            lk["name"]: Link(
                name=lk["name"],
                a=lk["a"],
                b=lk["b"],
                link_class=lk["class"],
                bandwidth_gbps=float(lk["bandwidth_gbps"]),
                latency_us=float(lk["latency_us"]),
                up=bool(lk.get("up", True)),
            )
            for lk in d["links"]
        }
        nics = set(d.get("nics") or [g.nic for g in gpus.values()])
        return cls(
            name=d["name"],
            gpus=gpus,
            nics=nics,
            switches=switches,
            links=links,
            hosts=dict(d.get("hosts") or {}),
            nic_devices=dict(d.get("nic_devices") or {}),
            description=d.get("description", ""),
            references=list(d.get("references", [])),
        )

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.to_dict(), sort_keys=False)

    @classmethod
    def from_yaml(cls, text: str) -> Topology:
        return cls.from_dict(yaml.safe_load(text))

    @classmethod
    def load(cls, path: str | Path) -> Topology:
        return cls.from_yaml(Path(path).read_text(encoding="utf-8"))
