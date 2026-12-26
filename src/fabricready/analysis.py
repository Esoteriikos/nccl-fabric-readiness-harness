"""Finds slow rank pairs and the component that best explains them.

See PLAN.md, "Analysis", for the reasoning behind each step.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from statistics import NormalDist, median

from fabricready.records import Record, bus_bandwidth
from fabricready.schedule import Pair
from fabricready.topology import Topology


@dataclass(frozen=True)
class Settings:
    budget: float = 0.01  # chance of failing a healthy fabric on pair tests
    min_slowdown: float = 0.05  # smaller lasting differences between pairs are normal
    outlier_slowdown: float = 0.15  # a sample this much over its pair's median is an outlier
    stall_slowdown: float = 2.0  # and this much slower is a stall
    nominal_floor: float = 0.6  # share of the nominal link rate a whole class must reach
    baseline_slack: float = 0.1  # how much slower than the baseline run a class may be
    tie_margin: float = 3.0  # log-likelihood within which two explanations both stand


@dataclass(frozen=True)
class SlowPair:
    pair: Pair
    gpus: tuple[str, str]
    size_bytes: int
    slowdown: float  # median time over the healthy time of its class, minus one
    p_value: float


@dataclass(frozen=True)
class SlowTail:
    components: tuple[str, ...]
    slowdown: float  # threshold over the pair's own median that the outliers exceeded
    samples: int
    outliers: int
    rate_elsewhere: float
    p_value: float


@dataclass(frozen=True)
class Suspect:
    components: tuple[str, ...]  # measurements cannot tell these apart
    log_likelihood: float
    slow_pairs: int
    pairs: int


@dataclass
class Analysis:
    slow_pairs: list[SlowPair] = field(default_factory=list)
    slow_tails: list[SlowTail] = field(default_factory=list)
    slow_classes: list[str] = field(default_factory=list)
    suspects: list[Suspect] = field(default_factory=list)  # best first, all within the margin
    symptom: str | None = None
    pair_spread: float = 0.0  # standard deviation of log time between healthy pairs
    bandwidth: dict[str, float] = field(default_factory=dict)  # median GB/s per kind of test
    notes: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not (self.slow_pairs or self.slow_tails or self.slow_classes)


@dataclass(frozen=True)
class _Group:
    """Components crossed by exactly the same pairs with the same chances."""

    names: tuple[str, ...]
    weights: dict[Pair, float]


def analyse(
    topo: Topology,
    records: list[Record],
    baseline: list[Record] | None = None,
    settings: Settings | None = None,
) -> Analysis:
    settings = settings or Settings()
    result = Analysis()
    ranks = topo.ranks
    pairs = sorted({r.pair for r in records if r.pair is not None})
    classes = {p: topo.pair_class(ranks[p[0]], ranks[p[1]]) or "none" for p in pairs}
    medians = _medians(records, classes)
    for (op, size, _cls), time_us in medians.items():
        rate = bus_bandwidth(op, size, time_us, topo.world_size)
        result.bandwidth[_label(op, size, _cls)] = round(rate, 3)

    slow_classes = _check_classes(topo, classes, medians, baseline, settings, result)

    slowdown, result.pair_spread = _slowdowns(records, classes)

    result.slow_pairs = _shift_tests(
        ranks, classes, slowdown, result.pair_spread, settings, result.notes
    )
    groups = _component_groups(topo, pairs)
    # Stalls are counted against the pair's own median, so that a healthy pair that is
    # always a little slower than others does not look intermittent.
    jumps = {key: [x / median(xs) for x in xs] for key, xs in slowdown.items()}
    result.slow_tails = _tail_tests(groups, jumps, settings)

    if result.slow_pairs:
        slow = {s.pair for s in result.slow_pairs}
        counts = {p: (int(p in slow), 1) for p in pairs}
        sizes = {s.size_bytes for s in result.slow_pairs}
        largest = max(size for size, _ in slowdown)
        result.symptom = "low bandwidth" if largest in sizes else "high latency"
    elif result.slow_tails:
        worst = min(result.slow_tails, key=lambda t: t.p_value)
        counts = _outliers(jumps, worst.slowdown)
        result.symptom = "intermittent stalls"
    elif slow_classes - {""}:
        counts = {p: (int(classes[p] in slow_classes), 1) for p in pairs}
        result.symptom = "a whole class of paths is slow"
    else:
        return result
    result.suspects = _explain(groups, counts, settings.tie_margin)
    if not (result.slow_pairs or result.slow_tails):
        # Only a component that every slow pair crosses can slow a whole class.
        slow_total = sum(k for k, _ in counts.values())
        result.suspects = [s for s in result.suspects if s.slow_pairs == slow_total]
    return result


def _label(op: str, size: int, cls: str) -> str:
    return f"{op} {size}" if op != "pair" else f"{cls} {size}"


def _medians(
    records: Iterable[Record], classes: dict[Pair, str]
) -> dict[tuple[str, int, str], float]:
    times: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for r in records:
        cls = "" if r.pair is None else classes.get(r.pair, "none")
        times[r.op, r.size_bytes, cls].append(r.time_us)
    return {key: median(values) for key, values in times.items()}


def _slowdowns(
    records: Iterable[Record], classes: dict[Pair, str]
) -> tuple[dict[tuple[int, Pair], list[float]], float]:
    """Each sample over the healthy time of its class, and how much healthy pairs differ.

    Both come from the faster half of the pairs only. Every leaf-crossing pair touches two
    leaves, so in a fabric with four leaves one bad leaf slows half of the class, and the
    class median with it. The spread is the standard deviation of the logarithm.
    """
    times: dict[tuple[int, Pair], list[float]] = defaultdict(list)
    for r in records:
        if r.pair is not None:
            times[r.size_bytes, r.pair].append(r.time_us)
    typical: dict[tuple[int, str], list[float]] = defaultdict(list)
    for (size, pair), values in times.items():
        typical[size, classes[pair]].append(math.log(median(values)))
    for values in typical.values():
        values.sort()
    low, high = 0.1, 0.4
    width = NormalDist().inv_cdf(high) - NormalDist().inv_cdf(low)
    spread = median(
        [(_quantile(v, high) - _quantile(v, low)) / width for v in typical.values() if len(v) >= 8]
        or [0.0]
    )
    to_centre = -NormalDist().inv_cdf(0.25) * spread  # from the lower quartile
    healthy = {key: math.exp(_quantile(v, 0.25) + to_centre) for key, v in typical.items()}
    slowdown = {
        (size, pair): [t / healthy[size, classes[pair]] for t in values]
        for (size, pair), values in times.items()
    }
    return slowdown, spread


def _quantile(ordered: list[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    i = int(position)
    j = min(i + 1, len(ordered) - 1)
    return ordered[i] + (position - i) * (ordered[j] - ordered[i])


def _check_classes(
    topo: Topology,
    classes: dict[Pair, str],
    medians: dict[tuple[str, int, str], float],
    baseline: list[Record] | None,
    settings: Settings,
    result: Analysis,
) -> set[str]:
    """Is a whole class slow, which comparing its pairs with each other cannot show?"""
    slow: set[str] = set()
    if baseline is not None:
        known = _medians(baseline, classes)
        for key, time_us in medians.items():
            if key in known and time_us > known[key] * (1 + settings.baseline_slack):
                extra = time_us / known[key] - 1
                result.slow_classes.append(f"{_label(*key)}: {extra:.0%} slower than the baseline")
                slow.add(key[2])
        return slow
    nominal: dict[str, float] = {}
    for link_classes, cls in (
        (("nvlink",), "intra-node"),
        (("nic-leaf",), "same-leaf"),
        (("nic-leaf", "leaf-spine"), "cross-leaf"),
    ):
        rates = [lk.bandwidth_gbps for lk in topo.links.values() if lk.link_class in link_classes]
        nominal[cls] = min(rates, default=0.0)
    largest = max((size for op, size, _ in medians if op == "pair"), default=0)
    for (op, size, cls), time_us in medians.items():
        if op != "pair" or size != largest:
            continue
        rate = bus_bandwidth(op, size, time_us, topo.world_size)
        want = nominal.get(cls, 0.0)
        if rate < want * settings.nominal_floor:
            result.slow_classes.append(
                f"{_label(op, size, cls)}: {rate:.1f} GB/s, links are rated {want:.1f} GB/s"
            )
            slow.add(cls)
    return slow


def _shift_tests(
    ranks: list[str],
    classes: dict[Pair, str],
    slowdown: dict[tuple[int, Pair], list[float]],
    spread: float,
    settings: Settings,
    notes: list[str],
) -> list[SlowPair]:
    """Is a pair's median slower than the spread of healthy pairs explains?

    The unit is the pair, not the sample. Healthy pairs differ by a little, so a test on
    samples finds every one of them significant once there are enough samples. The spread
    is an estimate, and on generated timings its relative error is that of a standard
    deviation with one degree of freedom per five pairs, hence Student's t.
    """
    members: dict[tuple[int, str], int] = defaultdict(int)
    for size, pair in slowdown:
        members[size, classes[pair]] += 1
    tests: list[tuple[float, SlowPair]] = []
    for (size, p), values in slowdown.items():
        cls = classes[p]
        if members[size, cls] < 3 or spread == 0:
            note = f"{cls}: {members[size, cls]} pair(s), too few to compare with each other"
            if note not in notes:
                notes.append(note)
            continue
        typical = median(values)
        p_value = _t_tail(math.log(typical) / spread, len(classes) / 5)
        gpus = (ranks[p[0]], ranks[p[1]])
        tests.append((p_value, SlowPair(p, gpus, size, typical - 1, p_value)))
    significant = _holm(tests, settings.budget / 2)
    slow = [s for s in significant if s.slowdown >= settings.min_slowdown]
    return sorted(slow, key=lambda s: -s.slowdown)


def _tail_tests(
    groups: list[_Group], jumps: dict[tuple[int, Pair], list[float]], settings: Settings
) -> list[SlowTail]:
    """Does a component's traffic have more outliers than the rest? Fisher's exact test."""
    tests: list[tuple[float, SlowTail]] = []
    for limit in (settings.outlier_slowdown, settings.stall_slowdown):
        counts = _outliers(jumps, limit)
        all_slow = sum(k for k, _ in counts.values())
        total = sum(n for _, n in counts.values())
        for g in groups:
            k = sum(counts[p][0] for p in g.weights)
            n = sum(counts[p][1] for p in g.weights)
            if n == total:
                continue
            p_value = _hypergeometric_tail(k, n, all_slow, total)
            elsewhere = (all_slow - k) / (total - n)
            tests.append((p_value, SlowTail(g.names, limit, n, k, elsewhere, p_value)))
    return sorted(_holm(tests, settings.budget / 2), key=lambda t: t.p_value)


def _outliers(
    jumps: dict[tuple[int, Pair], list[float]], limit: float
) -> dict[Pair, tuple[int, int]]:
    """Per pair, over all sizes: samples slower than the limit, and samples in total."""
    counts: dict[Pair, tuple[int, int]] = {}
    for (_, p), xs in jumps.items():
        k, n = counts.get(p, (0, 0))
        counts[p] = (k + sum(x > 1 + limit for x in xs), n + len(xs))
    return counts


def _t_tail(t: float, freedom: float) -> float:
    """P(Student's t > t), by Wallace's approximation (1959)."""
    z = math.sqrt(freedom * math.log1p(t * t / freedom)) * (8 * freedom + 1) / (8 * freedom + 3)
    return 0.5 * math.erfc(math.copysign(z, t) / math.sqrt(2))


def _holm[T](tests: list[tuple[float, T]], budget: float) -> list[T]:
    """Holm's step-down: the chance of any false positive in the family is at most `budget`."""
    kept: list[T] = []
    for i, (p_value, item) in enumerate(sorted(tests, key=lambda t: t[0])):
        if p_value > budget / (len(tests) - i):
            break
        kept.append(item)
    return kept


def _hypergeometric_tail(k: int, n: int, slow: int, total: int) -> float:
    """P(at least k of n drawn samples are slow) when `slow` of `total` are."""
    if k <= max(0, n + slow - total):
        return 1.0

    def log_choose(a: int, b: int) -> float:
        return math.lgamma(a + 1) - math.lgamma(b + 1) - math.lgamma(a - b + 1)

    log_all = log_choose(total, n)
    return min(
        1.0,
        sum(
            math.exp(log_choose(slow, i) + log_choose(total - slow, n - i) - log_all)
            for i in range(k, min(n, slow) + 1)
        ),
    )


def _component_groups(topo: Topology, pairs: list[Pair]) -> list[_Group]:
    """Every component some pair may cross, merged where the pairs cannot tell them apart."""
    ranks = topo.ranks
    weights: dict[str, dict[Pair, float]] = defaultdict(dict)
    for pair in pairs:
        a, b = ranks[pair[0]], ranks[pair[1]]
        # The two directions of an exchange may take different routes.
        for name, w in topo.path_weights(a, b).items():
            weights[name][pair] = 1 - (1 - w) ** 2
        for gpu in (a, b):
            weights[gpu][pair] = 1.0
            if not topo.same_node(a, b):
                weights[f"{topo.gpus[gpu].node}:nics"][pair] = 1.0
    merged: dict[frozenset[tuple[Pair, float]], list[str]] = defaultdict(list)
    for name, w in weights.items():
        merged[frozenset((p, round(x, 9)) for p, x in w.items())].append(name)
    return [_Group(tuple(sorted(names)), weights[names[0]]) for names in merged.values()]


SLOW_RATES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97, 0.995)


def _explain(
    groups: list[_Group], counts: dict[Pair, tuple[int, int]], margin: float
) -> list[Suspect]:
    """Rank components by the likelihood of the slow counts if that component were at fault.

    A pair that crosses the faulty component is slow at one rate, every other pair at a
    lower one. Both rates are fitted per component. The prior q1^2 prefers a component
    whose traffic is consistently slow: otherwise "all four uplinks, half the time" fits
    as well as "one of the four uplinks, always".
    """
    all_slow = sum(k for k, _ in counts.values())
    all_samples = sum(m for _, m in counts.values())
    ranked: list[Suspect] = []
    for g in groups:
        crossing = [(w, *counts[p]) for p, w in g.weights.items() if p in counts]
        k_in = sum(k for _, k, _ in crossing)
        if k_in == 0:
            continue
        k_out, m_out = all_slow - k_in, all_samples - sum(m for _, _, m in crossing)
        q0 = min(0.99, (k_out + 0.5) / (m_out + 1))
        outside = k_out * math.log(q0) + (m_out - k_out) * math.log(1 - q0)
        best = -math.inf
        for q1 in SLOW_RATES:
            if q1 <= q0:
                continue
            total = outside + 2 * math.log(q1)
            for w, k, m in crossing:
                hit = k * math.log(q1) + (m - k) * math.log(1 - q1)
                miss = k * math.log(q0) + (m - k) * math.log(1 - q0)
                top = max(hit, miss)
                total += top + math.log(w * math.exp(hit - top) + (1 - w) * math.exp(miss - top))
            best = max(best, total)
        if best > -math.inf:
            touched = sum(k > 0 for _, k, _ in crossing)
            ranked.append(Suspect(g.names, best, touched, len(crossing)))
    ranked.sort(key=lambda s: -s.log_likelihood)
    return [s for s in ranked if s.log_likelihood >= ranked[0].log_likelihood - margin]
