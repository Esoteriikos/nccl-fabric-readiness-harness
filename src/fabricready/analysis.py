"""Finds slow rank pairs and the component that best explains them.

docs/writeup.md has the reasoning behind each step.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from statistics import median

from fabricready.evidence import (
    Evidence,
    Group,
    Healthy,
    Key,
    collect,
    estimate_healthy,
    outliers,
    pair_classes,
    pair_times,
)
from fabricready.records import Record, bus_bandwidth
from fabricready.schedule import Pair
from fabricready.stats import holm, hypergeometric_tail, log_mix, t_tail
from fabricready.topology import Topology


@dataclass(frozen=True)
class Settings:
    budget: float = 0.01  # chance of failing a healthy fabric on pair tests
    min_slowdown: float = 0.05  # smaller lasting differences between pairs are normal
    min_component_slowdown: float = 0.03  # the same, averaged over a component's pairs
    outlier_slowdown: float = 0.15  # a sample this much over its pair's median is an outlier
    stall_slowdown: float = 2.0  # and this much over it is a stall
    nominal_floor: float = 0.6  # share of the nominal link rate a whole class must reach
    baseline_slack: float = 0.1  # how much slower than the baseline run a class may be
    tie_margin: float = 3.0  # log-likelihood within which two explanations both stand
    sequential: bool = False  # part of the budget goes to looks before the last one
    interim_share: float = 0.25  # that part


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
    log_likelihood: float  # relative to a healthy fabric
    slow_pairs: int
    pairs: int


@dataclass
class Analysis:
    slow_pairs: list[SlowPair] = field(default_factory=list)
    slow_components: list[SlowComponent] = field(default_factory=list)
    slow_tails: list[SlowTail] = field(default_factory=list)
    slow_classes: list[str] = field(default_factory=list)
    suspects: list[Suspect] = field(default_factory=list)  # best first, all within the margin
    leads: list[Suspect] = field(default_factory=list)  # of a healthy look, for follow-up
    symptom: str | None = None
    pair_spread: float = 0.0  # standard deviation of log time between healthy pairs
    bandwidth: dict[str, float] = field(default_factory=dict)  # median GB/s per kind of test
    notes: list[str] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not (self.slow_pairs or self.slow_components or self.slow_tails or self.slow_classes)


def analyse(
    topo: Topology,
    records: list[Record],
    baseline: list[Record] | None = None,
    settings: Settings | None = None,
) -> Analysis:
    """The verdict on a complete run.

    A run that grew in stages was looked at after each one, so it is judged the same way: a
    fault counts if any look finds it. The suspects are ranked on all of the data.
    """
    settings = settings or Settings()
    last = max((r.stage for r in records), default=0)
    latest = look(topo, records, baseline, settings, final=True)
    result = latest
    if settings.sequential and not _pair_findings(latest):
        for stage in range(last - 1, -1, -1):
            earlier = look(topo, [r for r in records if r.stage <= stage], baseline, settings)
            if _pair_findings(earlier):
                result = earlier
                result.bandwidth, result.pair_spread = latest.bandwidth, latest.pair_spread
                times = pair_times(records)
                classes = pair_classes(topo, dict.fromkeys(p for _, p in times))
                healthy = estimate_healthy(times, classes)
                _explain(result, collect(topo, times, healthy), healthy, records, settings)
                break
    return result


def _pair_findings(result: Analysis) -> bool:
    return bool(result.slow_pairs or result.slow_components or result.slow_tails)


def look(
    topo: Topology,
    records: list[Record],
    baseline: list[Record] | None,
    settings: Settings,
    final: bool = False,
    leads: bool = False,
) -> Analysis:
    """Test everything measured so far, on every component.

    In a run that grows, the last look gets most of the budget: a strong fault passes any
    threshold early, and a weak one needs all of the data. The earlier looks share the
    rest, 6/(pi k)^2 of it for look k, which sums to one. No component is treated
    differently for having been a suspect before, so choosing what to measure by what was
    seen does not bias the test. `leads` asks for what to measure next if nothing is found.
    """
    result = Analysis()
    times = pair_times(records)
    classes = pair_classes(topo, dict.fromkeys(p for _, p in times))
    medians = _medians(records, times, classes)
    for (op, size, cls), time_us in medians.items():
        rate = bus_bandwidth(op, size, time_us, topo.world_size)
        result.bandwidth[_label(op, size, cls)] = round(rate, 3)
    slow_classes = _check_classes(topo, classes, medians, baseline, settings, result)

    healthy = estimate_healthy(times, classes)
    result.pair_spread = healthy.spread
    for (_, cls), n in sorted(healthy.members.items()):
        note = f"{cls}: {n} pair(s), too few to compare with each other"
        if n < 3 and note not in result.notes:
            result.notes.append(note)

    seen = collect(topo, times, healthy)
    budget = settings.budget
    if settings.sequential:
        k = 1 + max((r.stage for r in records), default=0)
        interim = settings.interim_share
        budget *= 1 - interim if final else interim * 6 / (math.pi * k) ** 2
    result.slow_pairs = _pair_tests(topo.ranks, seen, healthy, budget / 4, settings)
    result.slow_components = _component_tests(seen, healthy, budget / 4, settings)
    result.slow_tails = _tail_tests(seen, budget / 2, settings)
    _explain(result, seen, healthy, records, settings)

    if result.healthy:
        if leads:
            result.leads = _leads(seen, healthy, settings)
    elif not result.suspects and slow_classes - {""}:
        result.symptom = "a whole class of paths is slow"
        counts = {p: (int(cls in slow_classes), 1) for p, cls in classes.items()}
        slow_total = sum(k for k, _ in counts.values())
        # Only a component that every slow pair crosses can slow a whole class.
        ranked = _within_margin(_score_counts(seen.groups, counts), settings.tie_margin)
        result.suspects = [s for s in ranked if s.slow_pairs == slow_total]
    return result


def _explain(
    result: Analysis,
    seen: Evidence,
    healthy: Healthy,
    records: list[Record],
    settings: Settings,
) -> None:
    """Fill in the symptom and the suspects for whatever the tests found.

    Frequent stalls also move the median of a pair with few samples. So once anything is
    found, a lasting slowdown and stalls are both tried, and the one that explains more of
    the evidence names the suspects.

    Pairs that were also measured on their own are judged by that alone. A NIC on the wrong
    leaf slows innocent pairs that share a round with it, and here they are cleared.
    """
    shifts = [*result.slow_pairs, *result.slow_components]
    if not shifts and not result.slow_tails:
        return
    alone = pair_times(records, op="alone")
    if alone:
        seen = collect(seen.topo, pair_times(records) | alone, healthy)
    sizes = {s.size_bytes for s in shifts}
    largest = max(size for size, _ in seen.jumps)
    lasting = "low bandwidth" if largest in sizes else "high latency"
    options: list[tuple[str, list[Suspect]]] = []
    if shifts:
        options.append((lasting, _score_shift(seen, healthy, settings)))
    if result.slow_tails:
        worst = min(result.slow_tails, key=lambda t: t.p_value)
        counts = outliers(seen.jumps, worst.slowdown)
        options.append(("intermittent stalls", _score_counts(seen.groups, counts)))
    result.symptom, ranked = max(options, key=lambda o: o[1][0].log_likelihood if o[1] else 0.0)
    result.suspects = _within_margin(ranked, settings.tie_margin)


def _leads(seen: Evidence, healthy: Healthy, settings: Settings) -> list[Suspect]:
    """What would explain the little that is odd so far, best first. Not a finding."""
    best: dict[tuple[str, ...], Suspect] = {}
    rankings = [_score_shift(seen, healthy, settings)]
    for limit in (settings.outlier_slowdown, settings.stall_slowdown):
        rankings.append(_score_counts(seen.groups, outliers(seen.jumps, limit)))
    for s in (s for ranking in rankings for s in ranking):
        if s.components not in best or s.log_likelihood > best[s.components].log_likelihood:
            best[s.components] = s
    return sorted(best.values(), key=lambda s: (-s.log_likelihood, s.components))


def _label(op: str, size: int, cls: str) -> str:
    return f"{op} {size}" if op != "pair" else f"{cls} {size}"


def _medians(
    records: Iterable[Record], times: dict[Key, list[float]], classes: dict[Pair, str]
) -> dict[tuple[str, int, str], float]:
    """Median time per operation, size and class of pairs; the class of a collective is ""."""
    samples: dict[tuple[str, int, str], list[float]] = defaultdict(list)
    for r in records:
        if r.src is None:
            samples[r.op, r.size_bytes, ""].append(r.time_us)
    for (size, pair), values in times.items():
        samples["pair", size, classes.get(pair, "none")] += values
    return {key: median(values) for key, values in samples.items()}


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
        known = _medians(baseline, pair_times(baseline), classes)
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
    ranks: list[str], seen: Evidence, healthy: Healthy, budget: float, settings: Settings
) -> list[SlowPair]:
    """Is a pair slower than the spread of healthy pairs explains?

    The unit is the pair, not the sample: healthy pairs differ by a little, so a test on
    samples finds every one of them significant once there are enough samples.
    """
    tests: list[tuple[float, SlowPair]] = []
    for (size, p), x in seen.level.items():
        p_value = t_tail(x / seen.error[size, p], healthy.freedom)
        gpus = (ranks[p[0]], ranks[p[1]])
        tests.append((p_value, SlowPair(p, gpus, size, math.expm1(x), p_value)))
    slow = [s for s in holm(tests, budget) if s.slowdown >= settings.min_slowdown]
    return sorted(slow, key=lambda s: -s.slowdown)


def _component_tests(
    seen: Evidence, healthy: Healthy, budget: float, settings: Settings
) -> list[SlowComponent]:
    """The same question for the mean over pairs that surely cross a component.

    Asked for all of them together and for each class alone, since some faults slow only one.
    """
    tests: list[SlowComponent] = []
    for g in seen.groups:
        sure = [p for p, w in g.weights.items() if w > 0.999]
        tests += _mean_tests(g.names, sure, seen, healthy)
    significant = holm([(t.p_value, t) for t in tests], budget)
    slow = [c for c in significant if c.slowdown >= settings.min_component_slowdown]
    return sorted(slow, key=lambda c: c.p_value)


def _mean_tests(
    names: tuple[str, ...], pairs: list[Pair], seen: Evidence, healthy: Healthy
) -> list[SlowComponent]:
    """Mean slowdown of these pairs, per size, over all of them and per class.

    The differences between healthy pairs average out, so a smaller slowdown shows. The
    healthy time itself is an estimate, with about twice the variance of a mean over its
    class, and that error is shared by all pairs of the component.
    """
    found: list[SlowComponent] = []
    kinds = sorted({seen.classes[p] for p in pairs})
    subsets = [pairs]
    if len(kinds) > 1:
        subsets += [[p for p in pairs if seen.classes[p] == cls] for cls in kinds]
    for size in seen.sizes:
        for subset in subsets:
            own = [p for p in subset if (size, p) in seen.level]
            if len(own) < 2:
                continue
            mean = sum(seen.level[size, p] for p in own) / len(own)
            reference = min(healthy.members[size, seen.classes[p]] for p in own)
            own_error = math.sqrt(sum(seen.error[size, p] ** 2 for p in own)) / len(own)
            error = math.hypot(own_error, healthy.spread * math.sqrt(2 / reference))
            p_value = t_tail(mean / error, healthy.freedom)
            found.append(SlowComponent(names, size, math.expm1(mean), len(own), p_value))
    return found


def _tail_tests(seen: Evidence, budget: float, settings: Settings) -> list[SlowTail]:
    """Does a component's traffic have more outliers than the rest? Fisher's exact test.

    Outliers are counted against the pair's own median, so that a healthy pair that is
    always a little slower than others does not look intermittent.
    """
    tests: list[tuple[float, SlowTail]] = []
    for limit in (settings.outlier_slowdown, settings.stall_slowdown):
        counts = outliers(seen.jumps, limit)
        totals = _totals(counts)
        for g in seen.groups:
            test = _tail_test(g, counts, totals, limit)
            if test:
                tests.append((test.p_value, test))
    return sorted(holm(tests, budget), key=lambda t: t.p_value)


def _totals(counts: dict[Pair, tuple[int, int]]) -> tuple[int, int]:
    return sum(k for k, _ in counts.values()), sum(n for _, n in counts.values())


def _tail_test(
    g: Group, counts: dict[Pair, tuple[int, int]], totals: tuple[int, int], limit: float
) -> SlowTail | None:
    all_slow, total = totals
    k = sum(counts[p][0] for p in g.weights)
    n = sum(counts[p][1] for p in g.weights)
    if not 0 < n < total:
        return None
    p_value = hypergeometric_tail(k, n, all_slow, total)
    return SlowTail(g.names, limit, n, k, (all_slow - k) / (total - n), p_value)


# -- which component explains it --------------------------------------------


def _score_shift(seen: Evidence, healthy: Healthy, settings: Settings) -> list[Suspect]:
    """Rank components by the likelihood of the slowdowns if that component is at fault.

    A fault slows every pair of one class that crosses it, by an amount that is fitted, or
    none of that class: a NIC on the wrong leaf slows its same-leaf traffic only. Sparing a
    class is taken to be rare, so that a slow NIC is not blamed on its GPU, whose NVLink
    traffic is fine. Other pairs are healthy, apart from rare odd ones. The score is
    relative to a healthy fabric, summed over classes, minus a cost for each fitted
    amount. Of the message sizes only the clearest counts: what is peculiar to a pair shows
    at every size, so the sizes are not independent evidence.
    """

    def density(v: float, mean: float, sigma: float) -> float:
        z = (v - mean) / sigma
        return math.exp(-z * z / 2) / (sigma * math.sqrt(2 * math.pi))

    spread, level, classes = healthy.spread, seen.level, seen.classes
    odd = 0.01 * 0.25  # one pair in a hundred, anywhere over a wide range
    sound_density = {key: 0.99 * density(v, 0, seen.error[key]) + odd for key, v in level.items()}
    sizes = seen.sizes
    least = math.log1p(settings.min_component_slowdown)
    ranked: list[Suspect] = []
    for g in seen.groups:
        parts: dict[tuple[int, str], list[tuple[float, float, float, float]]] = defaultdict(list)
        slow: set[Pair] = set()
        for p, w in g.weights.items():
            for size in sizes:
                v = level.get((size, p))
                if v is not None:
                    parts[size, classes[p]].append(
                        (w, v, seen.error[size, p], sound_density[size, p])
                    )
                    if v > 3 * seen.error[size, p]:
                        slow.add(p)
        fits: dict[tuple[int, str], tuple[float, float]] = {}  # evidence, shift
        for key, part in parts.items():
            values = sorted(v for _, v, _, _ in part)
            above = [v for v in values if v > 2 * spread]
            shifts = {sum(values) / len(values)}
            if above:
                shifts |= {median(above), above[len(above) // 4]}
            for shift in shifts:
                if shift < least:
                    continue
                total = -FITTED
                for w, v, error, sound in part:
                    around = math.hypot(error, 0.1 * shift)
                    ratio = (0.99 * density(v, shift, around) + odd) / sound
                    total += math.log(w * 0.98 * ratio + 1 - w * 0.98)
                if total > fits.get(key, (0.0, 0.0))[0]:
                    fits[key] = (total, shift)
        most = {size: max((f[1] for k, f in fits.items() if k[0] == size)) for size, _ in fits}
        by_class: dict[str, list[float]] = defaultdict(list)
        for (size, cls), (evidence, shift) in fits.items():
            if shift >= COMPARABLE * most[size]:
                by_class[cls].append(evidence)
        score = sum(max(v) for v in by_class.values())
        score += SPARED * len({cls for _, cls in parts} - by_class.keys())
        if score > 0:
            ranked.append(Suspect(g.names, score, len(slow), len(g.weights)))
    return sorted(ranked, key=lambda s: -s.log_likelihood)


FITTED = 2.0  # cost of each fitted slowdown; at 1, noise on three pairs can pay for one
COMPARABLE = 0.1  # a fault that halves one kind of traffic does not slow another by 3 %
SPARED = math.log(0.02)  # a fault that leaves one class of its traffic alone
SLOW_RATES = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.97, 0.995)


def _score_counts(groups: list[Group], counts: dict[Pair, tuple[int, int]]) -> list[Suspect]:
    """Rank components by the likelihood of the slow counts if that component were at fault.

    A pair that crosses the faulty component is slow at one rate, every other pair at a
    lower one. Both rates are fitted per component. The score is relative to one rate for
    all pairs.
    """
    all_slow, all_samples = _totals(counts)
    if all_slow in (0, all_samples):
        level = 0.0
    else:
        q = all_slow / all_samples
        level = all_slow * math.log(q) + (all_samples - all_slow) * math.log(1 - q)
    ranked: list[Suspect] = []
    for g in groups:
        crossing = [(w, *counts[p]) for p, w in g.weights.items() if p in counts]
        k_in = sum(k for _, k, _ in crossing)
        if k_in == 0:
            continue
        alike = Counter(crossing)  # many pairs have the same counts
        k_out, m_out = all_slow - k_in, all_samples - sum(m for _, _, m in crossing)
        q0 = min(0.99, (k_out + 0.5) / (m_out + 1))
        outside = k_out * math.log(q0) + (m_out - k_out) * math.log(1 - q0)
        best = -math.inf
        for q1 in SLOW_RATES:
            if q1 <= q0:
                continue
            total = outside + 2 * math.log(q1)
            for (w, k, m), pairs in alike.items():
                hit = k * math.log(q1) + (m - k) * math.log(1 - q1)
                miss = k * math.log(q0) + (m - k) * math.log(1 - q0)
                total += pairs * log_mix(w, hit, miss)
            best = max(best, total)
        if best > -math.inf:
            touched = sum(k > 0 for _, k, _ in crossing)
            ranked.append(Suspect(g.names, best - level, touched, len(crossing)))
    return sorted(ranked, key=lambda s: -s.log_likelihood)


def _within_margin(ranked: list[Suspect], margin: float) -> list[Suspect]:
    return [s for s in ranked if s.log_likelihood >= ranked[0].log_likelihood - margin]
