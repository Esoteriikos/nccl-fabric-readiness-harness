"""Fault model: what can go wrong with a link or switch, and how it is injected.

Each fault names a component and a severity. `apply` turns a list of faults
into the runtime state the simulated backend reads: per-link bandwidth
factors, background load, retransmit probability, outage schedules and
rewired cabling. The static check sees only what an inventory tool would
see: admin state, negotiated speed and (with a cabling plan) neighbours.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any

from fabricready.topology import Topology

KINDS = (
    "degraded",
    "speed_downgrade",
    "intermittent",
    "flapping",
    "oversubscribed",
    "miscabled_rail",
)

SEVERITY_MEANING = {
    "degraded": "bandwidth factor left on the link (0.5 = half speed); invisible to static checks",
    "speed_downgrade": "bandwidth factor, and the link also negotiates that speed; static sees it",
    "intermittent": "probability that a transfer over the link suffers a retransmit penalty",
    "flapping": "fraction of time the link is down",
    "oversubscribed": "fraction of each uplink of the switch taken by background traffic",
    "miscabled_rail": "ignored; the NIC's link is moved to another leaf",
}


@dataclass(frozen=True)
class Fault:
    kind: str
    target: str  # link name, switch name or NIC name
    severity: float = 0.5
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown fault kind {self.kind!r}; choose from {KINDS}")

    @classmethod
    def parse(cls, text: str) -> Fault:
        """Parse `kind:target[:severity[:key=value,...]]`.

        Examples: `degraded:n1-nic3--leaf3:0.5`, `oversubscribed:leaf2:0.6`,
        `miscabled_rail:n2-nic1:0:to=leaf5`.
        """
        parts = text.split(":")
        if len(parts) < 2:
            raise ValueError(f"fault {text!r} needs at least kind:target")
        kind, target = parts[0], parts[1]
        severity = float(parts[2]) if len(parts) > 2 and parts[2] != "" else 0.5
        params: dict[str, Any] = {}
        if len(parts) > 3:
            for kv in ":".join(parts[3:]).split(","):
                if kv:
                    k, _, v = kv.partition("=")
                    params[k] = v
        return cls(kind, target, severity, params)

    def describe(self) -> str:
        extra = f" {self.params}" if self.params else ""
        return f"{self.kind} on {self.target} severity {self.severity:g}{extra}"


@dataclass
class Outage:
    """One link's up/down schedule in simulated microseconds."""

    intervals: list[tuple[float, float]]  # closed-open [start, end) intervals when down

    def down_until(self, t_us: float) -> float | None:
        """If the link is down at t, the time it comes back; else None."""
        for start, end in self.intervals:
            if start <= t_us < end:
                return end
            if start > t_us:
                return None
        return None


@dataclass
class FaultState:
    """Runtime effect of the faults on a topology copy."""

    topology: Topology
    faults: list[Fault]
    bw_factor: dict[str, float] = field(default_factory=dict)  # link -> factor
    background_load: dict[str, float] = field(default_factory=dict)  # link -> fraction
    retransmit: dict[str, tuple[float, float]] = field(default_factory=dict)  # link -> (p, x)
    outages: dict[str, Outage] = field(default_factory=dict)  # link -> schedule

    def capacity(self, link_name: str) -> float:
        lk = self.topology.links[link_name]
        cap = lk.speed_gbps * self.bw_factor.get(link_name, 1.0)
        return cap * (1.0 - self.background_load.get(link_name, 0.0))


def _flap_schedule(
    rng: random.Random, duty_down: float, period_us: float, horizon_us: float
) -> Outage:
    """Alternating up/down intervals with exponential lengths and the given duty cycle."""
    mean_down = max(1.0, period_us * duty_down)
    mean_up = max(1.0, period_us * (1.0 - duty_down))
    t = rng.expovariate(1.0 / mean_up)  # start up
    intervals: list[tuple[float, float]] = []
    while t < horizon_us:
        down = rng.expovariate(1.0 / mean_down)
        intervals.append((t, t + down))
        t += down + rng.expovariate(1.0 / mean_up)
    return Outage(intervals)


def apply(
    topology: Topology, faults: list[Fault], seed: int, horizon_us: float = 6e8
) -> FaultState:
    """Apply faults to a copy of the topology and return the runtime state.

    `horizon_us` bounds the flapping schedule (default 600 s of simulated time).
    """
    topo = topology.copy()
    state = FaultState(topo, list(faults))
    rng = random.Random(seed)
    for f in faults:
        if f.kind in ("degraded", "speed_downgrade"):
            lk = _link(topo, f.target)
            state.bw_factor[lk.name] = f.severity
            if f.kind == "speed_downgrade":
                lk.negotiated_gbps = lk.bandwidth_gbps * f.severity
        elif f.kind == "intermittent":
            lk = _link(topo, f.target)
            penalty = float(f.params.get("penalty", 3.0))
            state.retransmit[lk.name] = (f.severity, penalty)
        elif f.kind == "flapping":
            lk = _link(topo, f.target)
            period = float(f.params.get("period_us", 2e5))
            state.outages[lk.name] = _flap_schedule(rng, f.severity, period, horizon_us)
        elif f.kind == "oversubscribed":
            if f.target not in topo.switches:
                raise KeyError(f"oversubscribed needs a switch, {f.target!r} is not one")
            sw = topo.switches[f.target]
            uplink_class = "leaf-spine" if sw.tier == "leaf" else None
            for lk in topo.links_at(f.target, only_up=False):
                if uplink_class is None or lk.link_class == uplink_class:
                    state.background_load[lk.name] = f.severity
        elif f.kind == "miscabled_rail":
            nic = f.target
            if nic not in topo.nics:
                raise KeyError(f"miscabled_rail needs a NIC, {nic!r} is not one")
            links = [lk for lk in topo.links_at(nic, only_up=False) if lk.link_class == "nic-leaf"]
            if len(links) != 1:
                raise ValueError(f"{nic} has {len(links)} nic-leaf links, expected one")
            lk = links[0]
            old_leaf = lk.other(nic)
            leaves = sorted(
                s for s, sw in topo.switches.items() if sw.tier == "leaf" and s != old_leaf
            )
            if not leaves:
                raise ValueError("miscabled_rail needs at least two leaf switches")
            new_leaf = f.params.get("to") or leaves[rng.randrange(len(leaves))]
            topo.rewire(lk.name, old_leaf, new_leaf)
    return state


def _link(topo: Topology, name: str):
    try:
        return topo.links[name]
    except KeyError:
        raise KeyError(f"no link named {name!r}") from None
