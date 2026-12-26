"""A timing model of a GPU fabric with injectable faults. Drives the analysis in tests.

It implements runner.Timer. Each flow gets one route, picked at random among the
equal-cost paths when the model is built and kept for the whole run, the way an ECMP
hash or a subnet manager would. The analysis never sees the routes.

Every constant below is an assumption, not a measurement.
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from fabricready.inventory import Port, check_node
from fabricready.records import Record
from fabricready.schedule import MIB, Pair
from fabricready.topology import Link, Topology

T = TypeVar("T")

NOISE = 0.03  # log-normal sigma of one sample
PAIR_SPREAD = 0.01  # lasting difference between healthy pairs
STRAGGLER_P, STRAGGLER_MEAN = 0.02, 0.5  # rare slow samples, exponential extra time
NCCL_OVERHEAD_US = 8.0  # per exchange
SYNC_US = 60.0  # barrier between samples
RETRANSMIT_US = 1000.0
FLAP_PERIOD_US = 200_000.0

KINDS = {
    "degraded": "share of bandwidth left on a link; the port still reports full rate",
    "speed_downgrade": "share of bandwidth left on a link; the port reports the lower rate",
    "intermittent": "chance of a retransmit timeout per 64 MiB crossing a link",
    "flapping": "share of time a link is down",
    "oversubscribed": "share of a leaf's uplink bandwidth taken by other traffic",
    "miscabled_rail": "a NIC plugged into the next leaf; severity is ignored",
}


@dataclass(frozen=True)
class Fault:
    kind: str
    target: str  # link, except a leaf for oversubscribed and a NIC for miscabled_rail
    severity: float = 0.5

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown fault {self.kind!r}")

    def names(self) -> set[str]:
        """Component names that count as finding this fault."""
        if self.kind == "oversubscribed":
            return {f"{self.target}:uplinks"}
        return {self.target}


class FabricModel:
    def __init__(self, plan: Topology, faults: list[Fault], seed: int) -> None:
        self.rng = random.Random(seed)
        self.plan = plan
        self.topo = copy.deepcopy(plan)  # as cabled, which may differ from the plan
        self.ranks = plan.ranks
        self.clock_us = 0.0
        self.pair_us = 0.0  # spent on pair tests
        self.share: dict[str, float] = {}
        self.reported_share: dict[str, float] = {}
        self.retransmit: dict[str, float] = {}
        self.down: dict[str, list[tuple[float, float]]] = {}
        for fault in faults:
            self._inject(fault)
        self.routes: dict[Pair, list[tuple[Link, str]]] = {}
        self.spread: dict[Pair, float] = {}
        self.steady: dict[tuple[object, int], dict[Pair, float]] = {}

    def _inject(self, f: Fault) -> None:
        if f.kind in ("degraded", "speed_downgrade"):
            self.share[self.topo.links[f.target].name] = f.severity
            if f.kind == "speed_downgrade":
                self.reported_share[f.target] = f.severity
        elif f.kind == "intermittent":
            self.retransmit[self.topo.links[f.target].name] = f.severity
        elif f.kind == "flapping":
            t, outages = 0.0, []
            while t < 60e6:
                t += self.rng.expovariate(1 / (FLAP_PERIOD_US * (1 - f.severity)))
                length = self.rng.expovariate(1 / (FLAP_PERIOD_US * f.severity))
                outages.append((t, t + length))
                t += length
            self.down[self.topo.links[f.target].name] = outages
        elif f.kind == "oversubscribed":
            for lk in self.topo.links_at(f.target):
                if lk.link_class == "leaf-spine":
                    self.share[lk.name] = 1 - f.severity
        elif f.kind == "miscabled_rail":
            leaves = sorted(s.name for s in self.topo.switches.values() if s.tier == "leaf")
            (lk,) = (x for x in self.topo.links_at(f.target) if x.link_class == "nic-leaf")
            old = lk.other(f.target)
            new = leaves[(leaves.index(old) + 1) % len(leaves)]
            lk.a, lk.b = f.target, new
            self.topo.rebuild_adjacency()

    # -- runner.Timer -------------------------------------------------------

    def allreduce(self, size_bytes: int) -> float:
        n = len(self.ranks)
        return self._collective(2 * (n - 1) / n * size_bytes)

    def alltoall(self, size_bytes: int) -> float:
        n = len(self.ranks)
        return self._collective((n - 1) / n * size_bytes)

    def exchange(self, pairs: tuple[Pair, ...], size_bytes: int, train: int) -> dict[Pair, float]:
        if (pairs, size_bytes) not in self.steady:
            flows = [f for i, j in pairs for f in ((i, j), (j, i))]
            load = Counter((lk.name, v) for f in flows for lk, v in self._route(f))
            self.steady[pairs, size_bytes] = {
                (i, j): max(self._flow_us(f, size_bytes, load) for f in ((i, j), (j, i)))
                for i, j in pairs
            }
        times: dict[Pair, float] = {}
        for i, j in pairs:
            each = self.steady[pairs, size_bytes][i, j]
            total = each * train * self._noise() * self._pair_spread((i, j))
            links: set[str] = set()
            if self.retransmit or self.down:
                links = {lk.name for f in ((i, j), (j, i)) for lk, _ in self._route(f)}
            for name in links & self.retransmit.keys():
                p = 1 - (1 - self.retransmit[name]) ** (size_bytes * train / (64 * MIB))
                total += RETRANSMIT_US * (self.rng.random() < p)
            for name in links & self.down.keys():
                total += self._outage_us(name, self.clock_us, self.clock_us + total)
            times[i, j] = total / train
        took = max(times.values(), default=0.0) * train + SYNC_US
        self.clock_us += took
        self.pair_us += took
        return times

    def gather(self, records: list[Record]) -> list[list[Record]]:
        return [records]

    def decide(self, make: Callable[[], T]) -> T:
        return make()

    def elapsed_s(self) -> float:
        return self.clock_us / 1e6

    # -- the static check, through the product's own code --------------------

    def inventory(self) -> list[str]:
        """What the NIC ports report at a random moment. Switch ports are not visible."""
        now = self.rng.uniform(0, 30e6)
        ports: dict[str, Port] = {}
        problems: list[str] = []
        for node in self.plan.nodes:
            for gpu in self.plan.gpus.values():
                if gpu.node != node:
                    continue
                (lk,) = (x for x in self.topo.links_at(gpu.nic) if x.link_class == "nic-leaf")
                down = any(a <= now < b for a, b in self.down.get(lk.name, []))
                rate = lk.bandwidth_gbps * 8 * self.reported_share.get(lk.name, 1.0)
                ports[f"{self.plan.nic_devices[gpu.nic]}:1"] = Port(
                    "DOWN" if down else "ACTIVE", rate
                )
            problems += check_node(self.plan, node, ports)
        return problems

    # -- internals ----------------------------------------------------------

    def _route(self, flow: Pair) -> list[tuple[Link, str]]:
        """Links crossed and the end each is entered from, which gives the direction."""
        if flow not in self.routes:
            src, dst = self.ranks[flow[0]], self.ranks[flow[1]]
            dist, _ = self.topo._count_paths(dst, (src, dst), goal=src)
            route, v = [], src
            while v != dst:
                nearer = [
                    lk for lk in self.topo.links_at(v) if dist.get(lk.other(v)) == dist[v] - 1
                ]
                lk = self.rng.choice(nearer)
                route.append((lk, v))
                v = lk.other(v)
            self.routes[flow] = route
        return self.routes[flow]

    def _flow_us(self, flow: Pair, size_bytes: int, load: Counter[tuple[str, str]]) -> float:
        route = self._route(flow)
        rate = min(
            lk.bandwidth_gbps * self.share.get(lk.name, 1.0) / load[lk.name, v] for lk, v in route
        )
        return NCCL_OVERHEAD_US + sum(lk.latency_us for lk, _ in route) + size_bytes / rate / 1e3

    def _collective(self, bus_bytes: float) -> float:
        """Every GPU sends at the pace of the slowest NIC or uplink."""
        network = [lk for lk in self.topo.links.values() if lk.link_class != "nvlink"]
        rate = min(lk.bandwidth_gbps * self.share.get(lk.name, 1.0) for lk in network)
        gpus_per_node = len(self.ranks) // len(self.topo.nodes)
        return (50.0 + bus_bytes / (rate * gpus_per_node) / 1e3) * self._noise()

    def _noise(self) -> float:
        slow = self.rng.random() < STRAGGLER_P
        return self.rng.lognormvariate(0, NOISE) * (
            1 + (self.rng.expovariate(1 / STRAGGLER_MEAN) if slow else 0)
        )

    def _pair_spread(self, pair: Pair) -> float:
        if pair not in self.spread:
            self.spread[pair] = self.rng.lognormvariate(0, PAIR_SPREAD)
        return self.spread[pair]

    def _outage_us(self, link: str, start: float, end: float) -> float:
        """Time a transfer in [start, end) spends waiting for the link to come back."""
        return sum(b - max(a, start) for a, b in self.down[link] if a < end and b > start)
