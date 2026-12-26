"""Finds slow rank pairs and the component that best explains them.

docs/writeup.md has the reasoning behind each step.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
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
    min_component_slowdown: float = 0.03  # the same, averaged over a component's pairs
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
class SlowComponent:
    components: tuple[str, ...]
    size_bytes: int
    slowdown: float  # mean over its pairs
    pairs: int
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
    slow_components: list[SlowComponent] = field(default_factory=list)
    slow_tails: list[SlowTail] = field(default_factory=list)
    slow_classes: list[str] = field(default_factory=list)
    suspects: list[Suspect] = field(default_factory=list)  # best first, all within the margin
    symptom: str | None = None
    pair_spread: float = 0.0  # standard deviation of log time between healthy pairs
    bandwidth: dict[str, float] = field(default_factory=dict)  # median GB/s per kind of test
    notes: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not (self.slow_pairs or self.slow_components or self.slow_tails or self.slow_classes)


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

    groups = _component_groups(topo, pairs)
    level = {key: math.log(median(xs)) for key, xs in slowdown.items()}
    members = Counter((size, classes[p]) for size, p in slowdown)
    for (_, cls), n in sorted(members.items()):
        note = f"{cls}: {n} pair(s), too few to compare with each other"
        if n < 3 and note not in result.notes:
            result.notes.append(note)
    comparable = {
        (size, p): x
        for (size, p), x in level.items()
        if result.pair_spread > 0 and members[size, classes[p]] >= 3
    }
    freedom = len(pairs) / 5
    result.slow_pairs = _pair_tests(ranks, comparable, result.pair_spread, freedom, settings)
    result.slow_components = _component_tests(
        groups, comparable, classes, members, result.pair_spread, freedom, settings
    )
    # Stalls are counted against the pair's own median, so that a healthy pair that is
    # always a little slower than others does not look intermittent.
    jumps = {key: [x / math.exp(level[key]) for x in xs] for key, xs in slowdown.items()}
    result.slow_tails = _tail_tests(groups, jumps, settings)

    shifts = [*result.slow_pairs, *result.slow_components]
    if shifts:
        sizes = {s.size_bytes for s in shifts}
        largest = max(size for size, _ in slowdown)
        result.symptom = "low bandwidth" if largest in sizes else "high latency"
        result.suspects = _explain_shift(groups, comparable, classes, result.pair_spread, settings)
    elif result.slow_tails:
        result.symptom = "intermittent stalls"
        worst = min(result.slow_tails, key=lambda t: t.p_value)
        result.suspects = _explain_counts(groups, _outliers(jumps, worst.slowdown), settings)
    elif slow_classes - {""}:
        result.symptom = "a whole class of paths is slow"
        counts = {p: (int(classes[p] in slow_classes), 1) for p in pairs}
        slow_total = sum(k for k, _ in counts.values())
        # Only a component that every slow pair crosses can slow a whole class.
        result.suspects = [
            s for s in _explain_counts(groups, counts, settings) if s.slow_pairs == slow_total
        ]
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


def _pair_tests(
    ranks: list[str],
    level: dict[tuple[int, Pair], float],
    spread: float,
    freedom: float,
    settings: Settings,
) -> list[SlowPair]:
    """Is a pair slower than the spread of healthy pairs explains?

    `level` is the logarithm of a pair's slowdown. The unit is the pair, not the sample:
    healthy pairs differ by a little, so a test on samples finds every one of them
    significant once there are enough samples. The spread is an estimate, and on generated
    timings its relative error is that of a standard deviation with one degree of freedom
    per five pairs, hence Student's t.
    """
    tests: list[tuple[float, SlowPair]] = []
    for (size, p), x in level.items():
        p_value = _t_tail(x / spread, freedom)
        gpus = (ranks[p[0]], ranks[p[1]])
        tests.append((p_value, SlowPair(p, gpus, size, math.expm1(x), p_value)))
    significant = _holm(tests, settings.budget / 4)
    slow = [s for s in significant if s.slowdown >= settings.min_slowdown]
    return sorted(slow, key=lambda s: -s.slowdown)


def _component_tests(
    groups: list[_Group],
    level: dict[tuple[int, Pair], float],
    classes: dict[Pair, str],
    members: Counter[tuple[int, str]],
    spread: float,
    freedom: float,
    settings: Settings,
) -> list[SlowComponent]:
    """The same question for the mean over pairs that surely cross a component.

    Asked for all of them together and for each class alone, since some faults slow only one.
    The differences between healthy pairs average out, so a smaller slowdown shows. The
    healthy time itself is estimated from the class, with about twice the variance of a
    mean, and that error is shared by all pairs of the component.
    """
    tests: list[tuple[float, SlowComponent]] = []
    for size in sorted({size for size, _ in level}):
        for g in groups:
            sure = [p for p, w in g.weights.items() if w > 0.999 and (size, p) in level]
            kinds = sorted({classes[p] for p in sure})
            subsets = [sure] + [[p for p in sure if classes[p] == c] for c in kinds]
            for own in subsets if len(kinds) > 1 else [sure]:
                if len(own) < 2:
                    continue
                mean = sum(level[size, p] for p in own) / len(own)
                reference = min(members[size, classes[p]] for p in own)
                error = spread * math.sqrt(1 / len(own) + 2 / reference)
                p_value = _t_tail(mean / error, freedom)
                found = SlowComponent(g.names, size, math.expm1(mean), len(own), p_value)
                tests.append((p_value, found))
    significant = _holm(tests, settings.budget / 4)
    slow = [c for c in significant if c.slowdown >= settings.min_component_slowdown]
    return sorted(slow, key=lambda c: c.p_value)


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


SPARED = math.log(0.02)  # a fault that leaves one class of its traffic alone
SLOW_RATES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97, 0.995)


def _explain_shift(
    groups: list[_Group],
    level: dict[tuple[int, Pair], float],
    classes: dict[Pair, str],
    spread: float,
    settings: Settings,
) -> list[Suspect]:
    """Rank components by the likelihood of the slowdowns if that component is at fault.

    A fault slows every pair of one class that crosses it, by an amount that is fitted, or
    none of that class: a NIC on the wrong leaf slows its same-leaf traffic only. Sparing a
    class is taken to be rare, so that a slow NIC is not blamed on its GPU, whose NVLink
    traffic is fine. Other pairs are healthy, apart from rare odd ones. The score is
    relative to a healthy fabric, summed over sizes and classes, minus one for each fitted
    amount.
    """

    def density(v: float, mean: float, sigma: float) -> float:
        z = (v - mean) / sigma
        return math.exp(-z * z / 2) / (sigma * math.sqrt(2 * math.pi))

    odd = 0.01 * 0.25  # one pair in a hundred, anywhere over a wide range
    healthy = {key: 0.99 * density(v, 0, spread) + odd for key, v in level.items()}
    sizes = sorted({size for size, _ in level})
    least = math.log1p(settings.min_component_slowdown)
    ranked: list[Suspect] = []
    for g in groups:
        parts: dict[tuple[int, str], list[tuple[float, float, float]]] = defaultdict(list)
        slow: set[Pair] = set()
        for p, w in g.weights.items():
            for size in sizes:
                v = level.get((size, p))
                if v is not None:
                    parts[size, classes[p]].append((w, v, healthy[size, p]))
                    if v > 3 * spread:
                        slow.add(p)
        score = 0.0
        touched: set[str] = set()
        for (_, cls), part in parts.items():
            values = sorted(v for _, v, _ in part)
            above = [v for v in values if v > 2 * spread]
            shifts = {sum(values) / len(values)}
            if above:
                shifts |= {median(above), above[len(above) // 4]}
            best = 0.0
            for shift in shifts:
                if shift < least:
                    continue
                around = math.hypot(spread, 0.1 * shift)
                total = -1.0
                for w, v, sound in part:
                    ratio = (0.99 * density(v, shift, around) + odd) / sound
                    total += math.log(w * 0.98 * ratio + 1 - w * 0.98)
                best = max(best, total)
            score += best
            if best > 0:
                touched.add(cls)
        score += SPARED * len({cls for _, cls in parts} - touched)
        if score > 0:
            ranked.append(Suspect(g.names, score, len(slow), len(g.weights)))
    return _within_margin(ranked, settings.tie_margin)


def _within_margin(ranked: list[Suspect], margin: float) -> list[Suspect]:
    ranked = sorted(ranked, key=lambda s: -s.log_likelihood)
    return [s for s in ranked if s.log_likelihood >= ranked[0].log_likelihood - margin]


def _explain_counts(
    groups: list[_Group], counts: dict[Pair, tuple[int, int]], settings: Settings
) -> list[Suspect]:
    """Rank components by the likelihood of the slow counts if that component were at fault.

    A pair that crosses the faulty component is slow at one rate, every other pair at a
    lower one. Both rates are fitted per component.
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
    return _within_margin(ranked, settings.tie_margin)
