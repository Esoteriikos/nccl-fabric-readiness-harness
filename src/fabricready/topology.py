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


@dataclass(frozen=True)
class Exit:
    names: tuple[str, ...]  # link to the NIC, the NIC, and its link to the leaf
    leaf: str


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
    _between_switches: dict[str, list[Link]] = field(default_factory=dict, repr=False)
    _node_nics: dict[str, set[str]] = field(default_factory=dict, repr=False)
    _joined: dict[tuple[str, str], bool] = field(default_factory=dict, repr=False)
    _weights: dict[tuple[str, str], dict[str, float]] = field(default_factory=dict, repr=False)
    _exits: dict[str, Exit | None] = field(default_factory=dict, repr=False)
    _footprints: dict[tuple[str, str], tuple[str | None, tuple[str, ...]]] = field(
        default_factory=dict, repr=False
    )

    def __post_init__(self) -> None:
        self.rebuild_adjacency()

    def rebuild_adjacency(self) -> None:
        self._adj = {}
        self._joined = {}
        self._weights = {}
        self._exits = {}
        self._footprints = {}
        for link in self.links.values():
            self._adj.setdefault(link.a, []).append(link)
            self._adj.setdefault(link.b, []).append(link)
        for v in list(self.gpus) + list(self.nics) + list(self.switches):
            self._adj.setdefault(v, [])
        self._between_switches = {
            v: [lk for lk in self._adj[v] if lk.other(v) not in self.nics] for v in self.switches
        }
        self._node_nics = {}
        for g in self.gpus.values():
            self._node_nics.setdefault(g.node, set()).add(g.nic)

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
        way_out = self._exit(gpu)
        if way_out:
            return way_out.leaf
        nic = self.gpus[gpu].nic
        for lk in self.links_at(nic, only_up=False):
            if lk.link_class == "nic-leaf":
                return lk.other(nic)
        raise ValueError(f"{nic} has no link to a leaf switch")

    def _exit(self, gpu: str) -> Exit | None:
        """The only way from a GPU to other nodes: its NIC and one leaf. None if not so plain."""
        if gpu not in self._exits:
            nic = self.gpus[gpu].nic
            up = [lk for lk in self._adj[gpu] if lk.other(gpu) == nic]
            out = [lk for lk in self._adj[nic] if lk.other(nic) != gpu]
            plain = len(up) == len(out) == 1 and up[0].up and out[0].up
            plain = plain and out[0].other(nic) in self.switches
            names = (up[0].name, nic, out[0].name) if plain else ()
            self._exits[gpu] = Exit(names, out[0].other(nic)) if plain else None
        return self._exits[gpu]

    def footprint(self, a: str, b: str) -> tuple[str | None, tuple[str, ...]]:
        """The class of a pair, and the leaves whose uplinks it needs."""
        key = (a, b)
        if key not in self._footprints:
            cls = self.pair_class(a, b)
            leaves = (self.leaf_of(a), self.leaf_of(b)) if cls == "cross-leaf" else ()
            self._footprints[key] = (cls, leaves)
        return self._footprints[key]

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
        own, leaves = self.exchange_parts(a, b)
        return own | self.weights_between(*leaves) if leaves else own

    def exchange_parts(self, a: str, b: str) -> tuple[dict[str, float], tuple[str, str] | None]:
        """The same in two parts: what is particular to the pair, and the leaves it joins.

        All pairs that join the same two leaves share what lies between, `weights_between`.
        """
        own = {a: 1.0, b: 1.0}
        if self.same_node(a, b):
            return own | self.weights_between(a, b), None
        own |= {f"{self.gpus[gpu].node}:nics": 1.0 for gpu in (a, b)}
        ways = (self._exit(a), self._exit(b))
        if ways[0] is None or ways[1] is None:
            return own | self.weights_between(a, b), None
        own |= dict.fromkeys((*ways[0].names, *ways[1].names), 1.0)
        leaves = sorted((ways[0].leaf, ways[1].leaf))
        return own, (leaves[0], leaves[1])

    def weights_between(self, a: str, b: str) -> dict[str, float]:
        """Chance that at least one direction crosses each component; they may differ in route."""
        key = (a, b) if a < b else (b, a)
        if key not in self._weights:
            one_way = self.path_weights(a, b)
            self._weights[key] = {n: round(1 - (1 - w) ** 2, 9) for n, w in one_way.items()}
        return self._weights[key]

    def path_weights(self, src: str, dst: str) -> dict[str, float]:
        """Chance that one direction crosses each link, NIC and switch between two vertices."""
        up, n_up = self._count_paths(src, (src, dst), goal=dst)
        down, n_down = self._count_paths(dst, (src, dst), goal=src)
        if dst not in up:
            return {}
        total, length = n_up[dst], up[dst]
        weights: dict[str, float] = {}
        for v in up:
            if v not in self.gpus and v in down and up[v] + down[v] == length:
                weights[v] = n_up[v] * n_down[v] / total
                for lk in self.links_at(v):
                    w = lk.other(v)
                    if w not in up:
                        continue
                    for near, far in ((v, w), (w, v)):
                        if near in up and far in down and up[near] + 1 + down[far] == length:
                            weights[lk.name] = n_up[near] * n_down[far] / total
                            if lk.link_class == "leaf-spine":
                                leaf = near if self.switches[near].tier == "leaf" else far
                                weights[f"{leaf}:uplinks"] = 1.0
        return weights

    def _count_paths(
        self, start: str, ends: tuple[str, str], goal: str | None = None
    ) -> tuple[dict[str, int], dict[str, int]]:
        """BFS distance and number of shortest paths from start, no farther than the goal.

        Never through a third GPU or a third node's NIC. Those NICs are most of what hangs
        off a leaf, so leaving them out also makes this fast on large fabrics.
        """
        nics: dict[str, list[Link]] = {}  # of the two ends, by the switch they hang off
        for end in ends:
            for nic in self._node_nics[self.gpus[end].node] if end in self.gpus else ():
                for lk in self._adj[nic]:
                    if lk.other(nic) in self.switches:
                        nics.setdefault(lk.other(nic), []).append(lk)
        dist, count = {start: 0}, {start: 1}
        queue = deque([start])
        while queue:
            v = queue.popleft()
            if goal in dist and dist[v] >= dist[goal]:
                break
            if v in self.gpus and v not in ends:
                continue
            links = self._adj[v]
            if v in self.switches:
                links = self._between_switches[v] + nics.get(v, [])
            for lk in links:
                if not lk.up:
                    continue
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
