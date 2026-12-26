"""Topology: nodes, GPUs, NICs, switches and links, loaded from YAML.

A topology is an undirected graph. Vertices are GPUs, NICs and switches; edges
are links with a class, a nominal bandwidth, a latency, an admin state and a
negotiated speed. Paths are shortest paths by hop count; among equal-cost
paths one is chosen by a deterministic hash of the rank pair (ECMP).
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

LinkClass = str  # "nvlink" | "nic-leaf" | "leaf-spine" | "pcie"


@dataclass
class Link:
    name: str
    a: str
    b: str
    link_class: LinkClass
    bandwidth_gbps: float  # nominal, in GB/s (bytes), not Gbit/s
    latency_us: float
    up: bool = True
    negotiated_gbps: float | None = None  # None means equal to nominal

    @property
    def speed_gbps(self) -> float:
        return self.bandwidth_gbps if self.negotiated_gbps is None else self.negotiated_gbps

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
    expected_neighbours: dict[str, str] = field(default_factory=dict)
    description: str = ""
    references: list[str] = field(default_factory=list)
    _adj: dict[str, list[Link]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._rebuild_adjacency()

    def _rebuild_adjacency(self) -> None:
        self._adj = {}
        for link in self.links.values():
            self._adj.setdefault(link.a, []).append(link)
            self._adj.setdefault(link.b, []).append(link)
        for v in list(self.gpus) + list(self.nics) + list(self.switches):
            self._adj.setdefault(v, [])

    # -- ranks ------------------------------------------------------------

    @property
    def ranks(self) -> list[str]:
        """GPU names ordered by node then index: rank i is ranks[i]."""
        return sorted(self.gpus, key=lambda g: (self.gpus[g].node, self.gpus[g].index))

    @property
    def world_size(self) -> int:
        return len(self.gpus)

    def rank_of(self, gpu: str) -> int:
        return self.ranks.index(gpu)

    # -- paths ------------------------------------------------------------

    def links_at(self, vertex: str, *, only_up: bool = True) -> list[Link]:
        return [lk for lk in self._adj.get(vertex, []) if lk.up or not only_up]

    def path(self, src: str, dst: str, salt: str = "") -> list[Link] | None:
        """Shortest path from src to dst as a list of links, or None if unreachable.

        A path never forwards through a third GPU unless nothing else connects the
        two (rail-only fabrics), which is how NCCL point-to-point traffic behaves.
        Among equal-cost next hops the choice is a deterministic hash of
        (src, dst, salt), which stands in for ECMP hashing of a flow.
        """
        if src == dst:
            return []
        found = self._path(src, dst, salt, transit_gpus=False)
        if found is None:
            found = self._path(src, dst, salt, transit_gpus=True)
        return found

    def _transit_ok(self, v: str, src: str, dst: str, transit_gpus: bool) -> bool:
        return transit_gpus or v in (src, dst) or v not in self.gpus

    def _path(self, src: str, dst: str, salt: str, transit_gpus: bool) -> list[Link] | None:
        # BFS from dst gives the distance of every vertex to dst.
        dist: dict[str, int] = {dst: 0}
        queue = deque([dst])
        while queue:
            v = queue.popleft()
            if not self._transit_ok(v, src, dst, transit_gpus) and v != dst:
                continue
            for lk in self.links_at(v):
                w = lk.other(v)
                if w not in dist:
                    dist[w] = dist[v] + 1
                    queue.append(w)
        if src not in dist:
            return None
        # Walk from src towards dst, hashing among equal-cost candidates.
        path: list[Link] = []
        v = src
        while v != dst:
            candidates = sorted(
                (lk for lk in self.links_at(v) if dist.get(lk.other(v), 1 << 30) == dist[v] - 1),
                key=lambda lk: lk.name,
            )
            if not candidates:
                return None
            if len(candidates) == 1:
                chosen = candidates[0]
            else:
                h = hashlib.blake2b(f"{src}|{dst}|{salt}|{v}".encode(), digest_size=8).digest()
                chosen = candidates[int.from_bytes(h, "big") % len(candidates)]
            path.append(chosen)
            v = chosen.other(v)
        return path

    def all_paths_links(self, src: str, dst: str) -> set[str]:
        """Names of every link that lies on some shortest path from src to dst."""
        if src == dst:
            return set()
        dist_from_src = self._bfs(src, avoid_gpus_except=(src, dst))
        dist_from_dst = self._bfs(dst, avoid_gpus_except=(src, dst))
        if dst not in dist_from_src:
            dist_from_src = self._bfs(src)
            dist_from_dst = self._bfs(dst)
        if dst not in dist_from_src:
            return set()
        d = dist_from_src[dst]
        return {
            lk.name
            for lk in self.links.values()
            if lk.up
            and (
                dist_from_src.get(lk.a, 1 << 30) + 1 + dist_from_dst.get(lk.b, 1 << 30) == d
                or dist_from_src.get(lk.b, 1 << 30) + 1 + dist_from_dst.get(lk.a, 1 << 30) == d
            )
        }

    def _bfs(self, start: str, avoid_gpus_except: tuple[str, ...] = ()) -> dict[str, int]:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            v = queue.popleft()
            if avoid_gpus_except and v in self.gpus and v not in avoid_gpus_except:
                continue
            for lk in self.links_at(v):
                w = lk.other(v)
                if w not in dist:
                    dist[w] = dist[v] + 1
                    queue.append(w)
        return dist

    def path_components(self, path: list[Link]) -> list[str]:
        """Links and switches crossed by a path, in order, link names and switch names."""
        comps: list[str] = []
        for lk in path:
            comps.append(lk.name)
            for end in (lk.a, lk.b):
                if end in self.switches and end not in comps:
                    comps.append(end)
        return comps

    def bottleneck_class(self, path: list[Link]) -> LinkClass:
        """Class of the slowest link on the path; "local" for an empty path."""
        if not path:
            return "local"
        return min(path, key=lambda lk: lk.speed_gbps).link_class

    def same_node(self, a: str, b: str) -> bool:
        return self.gpus[a].node == self.gpus[b].node

    def same_rail(self, a: str, b: str) -> bool:
        return self.gpus[a].index == self.gpus[b].index and not self.same_node(a, b)

    # -- mutation (used by the fault model) --------------------------------

    def rewire(self, link_name: str, old_end: str, new_end: str) -> None:
        lk = self.links[link_name]
        if lk.a == old_end:
            lk.a = new_end
        elif lk.b == old_end:
            lk.b = new_end
        else:
            raise ValueError(f"{old_end} is not an end of {link_name}")
        self._rebuild_adjacency()

    def copy(self) -> Topology:
        import copy

        return copy.deepcopy(self)

    # -- static checks (the baseline) --------------------------------------

    def static_check(self) -> list[str]:
        """What ibdiagnet/ethtool would report: down links, speed mismatches, bad cabling."""
        problems: list[str] = []
        for lk in self.links.values():
            if not lk.up:
                problems.append(f"{lk.name}: link down")
            elif lk.negotiated_gbps is not None and lk.negotiated_gbps < lk.bandwidth_gbps:
                problems.append(
                    f"{lk.name}: negotiated {lk.negotiated_gbps:g} GB/s,"
                    f" expected {lk.bandwidth_gbps:g} GB/s"
                )
        for port, expected in self.expected_neighbours.items():
            actual = {lk.other(port) for lk in self.links_at(port, only_up=False)}
            if expected not in actual:
                problems.append(f"{port}: cabled to {sorted(actual)}, plan says {expected}")
        return problems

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
                    "negotiated_gbps": lk.negotiated_gbps,
                }
                for lk in self.links.values()
            ],
            "expected_neighbours": dict(self.expected_neighbours),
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
                negotiated_gbps=lk.get("negotiated_gbps"),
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
            expected_neighbours=dict(d.get("expected_neighbours", {})),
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
