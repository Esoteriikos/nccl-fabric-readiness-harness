"""From samples to slowdowns: what each pair measured, relative to healthy pairs."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from statistics import NormalDist, median

from fabricready.records import Record
from fabricready.schedule import Pair
from fabricready.stats import quantile
from fabricready.topology import Topology

Key = tuple[int, Pair]  # message size, pair


MEDIAN = math.sqrt(math.pi / 2)  # how much noisier a median is than a mean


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
    lasting: float  # the part of the spread that more samples do not remove
    noise: float  # standard deviation of the log of one sample

    def error(self, samples: int) -> float:
        """Standard deviation of a healthy pair's log median over this many samples."""
        return math.hypot(self.lasting, self.noise * MEDIAN / math.sqrt(samples))

    def comparable(self, size: int, cls: str) -> bool:
        return self.spread > 0 and self.members[size, cls] >= 3


@dataclass(frozen=True)
class Evidence:
    """Slowdowns of a set of pairs."""

    topo: Topology
    classes: dict[Pair, str]
    level: dict[Key, float]  # log of the pair's median time over the healthy time
    error: dict[Key, float]  # what the level of a healthy pair may be off by
    jumps: dict[Key, list[float]]  # samples over the pair's own median

    @cached_property
    def groups(self) -> list[Group]:
        return component_groups(self.topo, self.classes)

    @cached_property
    def sizes(self) -> list[int]:
        """Message sizes at which pairs could be compared."""
        return sorted({size for size, _ in self.level})


def pair_times(records: Iterable[Record], op: str = "pair") -> dict[Key, list[float]]:
    """Samples per size and pair, from ordinary rounds or from pairs that ran alone."""
    times: dict[Key, list[float]] = defaultdict(list)
    for r in records:
        if r.op == op and r.src is not None and r.dst is not None:
            times[r.size_bytes, (r.src, r.dst)].append(r.time_us)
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
    # In a run with follow-up some pairs have ten samples and others hundreds. Taking one
    # spread for all of them would flag the pairs with few.
    residuals: list[float] = []
    for values in times.values():
        if len(values) > 1:
            middle, few = median(values), math.sqrt(len(values) / (len(values) - 1))
            residuals += [few * math.log(t / middle) for t in values]
    residuals.sort()
    noise = 0.0
    if residuals:
        middle_half = quantile(residuals, 0.75) - quantile(residuals, 0.25)
        noise = middle_half / (2 * NormalDist().inv_cdf(0.75))
    of_medians = [(noise * MEDIAN) ** 2 / len(values) for values in times.values()]
    lasting = math.sqrt(max(0.0, spread**2 - sum(of_medians) / max(1, len(of_medians))))
    to_centre = -NormalDist().inv_cdf(0.25) * spread  # from the lower quartile
    return Healthy(
        time_us={key: math.exp(quantile(v, 0.25) + to_centre) for key, v in typical.items()},
        spread=spread,
        members=Counter({key: len(v) for key, v in typical.items()}),
        freedom=len(classes) / 5,
        lasting=lasting,
        noise=noise,
    )


def collect(topo: Topology, times: dict[Key, list[float]], healthy: Healthy) -> Evidence:
    classes = pair_classes(topo, dict.fromkeys(p for _, p in times))
    level: dict[Key, float] = {}
    error: dict[Key, float] = {}
    jumps: dict[Key, list[float]] = {}
    for (size, pair), values in times.items():
        middle = median(values)
        jumps[size, pair] = [t / middle for t in values]
        if healthy.comparable(size, classes[pair]):
            level[size, pair] = math.log(middle / healthy.time_us[size, classes[pair]])
            error[size, pair] = healthy.error(len(values))
    return Evidence(topo, classes, level, error, jumps)


def component_groups(topo: Topology, pairs: Iterable[Pair]) -> list[Group]:
    """Every component some pair may cross, merged where the pairs cannot tell them apart."""
    ranks = topo.ranks
    weights: dict[str, dict[Pair, float]] = defaultdict(dict)
    joining: dict[tuple[str, str], list[Pair]] = defaultdict(list)
    for pair in pairs:
        own, leaves = topo.exchange_parts(ranks[pair[0]], ranks[pair[1]])
        for name, w in own.items():
            weights[name][pair] = w
        if leaves:
            joining[leaves].append(pair)
    # A leaf may have a hundred uplinks that nothing tells apart. Merge those first.
    between: dict[str, dict[tuple[str, str], float]] = defaultdict(dict)
    for leaves in joining:
        for name, w in topo.weights_between(*leaves).items():
            between[name][leaves] = w
    alike: dict[frozenset[tuple[tuple[str, str], float]], list[str]] = defaultdict(list)
    for name, crossed in between.items():
        alike[frozenset(crossed.items())].append(name)
    names_of = {name: [name] for name in weights}
    for names in alike.values():
        for leaves, w in between[names[0]].items():
            weights[names[0]].update(dict.fromkeys(joining[leaves], w))
        names_of[names[0]] = names

    merged: dict[frozenset[tuple[Pair, float]], list[str]] = defaultdict(list)
    for name, crossing in weights.items():
        merged[frozenset(crossing.items())].append(name)
    return [
        Group(tuple(sorted(n for name in names for n in names_of[name])), weights[names[0]])
        for names in merged.values()
    ]


def outliers(jumps: dict[Key, list[float]], limit: float) -> dict[Pair, tuple[int, int]]:
    """Per pair, over all sizes: samples slower than the limit, and samples in total."""
    counts: dict[Pair, tuple[int, int]] = {}
    for (_, p), xs in jumps.items():
        k, n = counts.get(p, (0, 0))
        counts[p] = (k + sum(x > 1 + limit for x in xs), n + len(xs))
    return counts
