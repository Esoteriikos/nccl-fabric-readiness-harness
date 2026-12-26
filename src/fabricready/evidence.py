"""From samples to slowdowns: what each pair measured, relative to healthy pairs."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from statistics import NormalDist, median

from fabricready.records import Record
from fabricready.schedule import Pair
from fabricready.stats import quantile
from fabricready.topology import Topology

Key = tuple[int, Pair]  # message size, pair


@dataclass(frozen=True)
class Group:
    """Components crossed by exactly the same pairs with the same chances."""

    names: tuple[str, ...]
    weights: dict[Pair, float]


@dataclass(frozen=True)
class Healthy:
    """What healthy pairs of each class do, estimated from the first pass."""

    time_us: dict[tuple[int, str], float]
    spread: float  # standard deviation of log time between healthy pairs
    members: Counter[tuple[int, str]]  # pairs the estimate rests on
    freedom: float

    def comparable(self, size: int, cls: str) -> bool:
        return self.spread > 0 and self.members[size, cls] >= 3


@dataclass(frozen=True)
class Evidence:
    """Slowdowns of a set of pairs."""

    classes: dict[Pair, str]
    level: dict[Key, float]  # log of the pair's median time over the healthy time
    jumps: dict[Key, list[float]]  # samples over the pair's own median
    groups: list[Group]


def pair_times(records: Iterable[Record], op: str = "pair") -> dict[Key, list[float]]:
    """Samples per size and pair, from ordinary rounds or from pairs that ran alone."""
    times: dict[Key, list[float]] = defaultdict(list)
    for r in records:
        if r.pair is not None and r.op == op:
            times[r.size_bytes, r.pair].append(r.time_us)
    return times


def pair_classes(topo: Topology, pairs: Iterable[Pair]) -> dict[Pair, str]:
    ranks = topo.ranks
    return {p: topo.pair_class(ranks[p[0]], ranks[p[1]]) or "none" for p in pairs}


def estimate_healthy(times: dict[Key, list[float]], classes: dict[Pair, str]) -> Healthy:
    """The healthy time of each class, and how much healthy pairs differ.

    Both come from the faster half of the pairs only. Every leaf-crossing pair touches two
    leaves, so in a fabric with four leaves one bad leaf slows half of the class, and the
    class median with it. The spread is an estimate, and on generated timings its relative
    error is that of a standard deviation with one degree of freedom per five pairs.
    """
    typical: dict[tuple[int, str], list[float]] = defaultdict(list)
    for (size, pair), values in times.items():
        typical[size, classes[pair]].append(math.log(median(values)))
    for values in typical.values():
        values.sort()
    low, high = 0.1, 0.4
    width = NormalDist().inv_cdf(high) - NormalDist().inv_cdf(low)
    spreads = [
        (quantile(v, high) - quantile(v, low)) / width for v in typical.values() if len(v) >= 8
    ]
    spread = median(spreads) if spreads else 0.0
    to_centre = -NormalDist().inv_cdf(0.25) * spread  # from the lower quartile
    return Healthy(
        time_us={key: math.exp(quantile(v, 0.25) + to_centre) for key, v in typical.items()},
        spread=spread,
        members=Counter({key: len(v) for key, v in typical.items()}),
        freedom=len(classes) / 5,
    )


def collect(topo: Topology, times: dict[Key, list[float]], healthy: Healthy) -> Evidence:
    classes = pair_classes(topo, dict.fromkeys(p for _, p in times))
    level: dict[Key, float] = {}
    jumps: dict[Key, list[float]] = {}
    for (size, pair), values in times.items():
        middle = median(values)
        jumps[size, pair] = [t / middle for t in values]
        if healthy.comparable(size, classes[pair]):
            level[size, pair] = math.log(middle / healthy.time_us[size, classes[pair]])
    return Evidence(classes, level, jumps, component_groups(topo, classes))


def component_groups(topo: Topology, pairs: Iterable[Pair]) -> list[Group]:
    """Every component some pair may cross, merged where the pairs cannot tell them apart."""
    ranks = topo.ranks
    weights: dict[str, dict[Pair, float]] = defaultdict(dict)
    for pair in pairs:
        for name, w in topo.exchange_weights(ranks[pair[0]], ranks[pair[1]]).items():
            weights[name][pair] = w
    merged: dict[frozenset[tuple[Pair, float]], list[str]] = defaultdict(list)
    for name, w in weights.items():
        merged[frozenset(w.items())].append(name)
    return [Group(tuple(sorted(names)), weights[names[0]]) for names in merged.values()]


def outliers(jumps: dict[Key, list[float]], limit: float) -> dict[Pair, tuple[int, int]]:
    """Per pair, over all sizes: samples slower than the limit, and samples in total."""
    counts: dict[Pair, tuple[int, int]] = {}
    for (_, p), xs in jumps.items():
        k, n = counts.get(p, (0, 0))
        counts[p] = (k + sum(x > 1 + limit for x in xs), n + len(xs))
    return counts
