"""Chooses what to measure next: the rank pairs that best separate the suspects."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from itertools import combinations

from fabricready.analysis import Settings, look
from fabricready.evidence import collect, estimate_healthy, pair_classes, pair_times
from fabricready.records import Record
from fabricready.runner import Batch
from fabricready.schedule import Pair, Round, Schedule
from fabricready.topology import Topology

ROUNDS = 6  # per batch, at the suspects, and as many over the whole fabric
GROWTH = 4  # or this fraction of all rounds so far, so that planning stays a small part
SHORTEST = 3  # rounds; a smaller last batch is not worth planning
ALONE = 16  # slow pairs to run again one at a time
SHARED = 0.25  # log slowdown above which a slow pair may have been sharing a link
LEADS = 4  # how many leads to follow at once
UNIVERSE = 2000  # pairs to choose from; all of them on fabrics of up to 63 GPUs


class FollowUp:
    """Called by the runner after the first pass and after every batch.

    Goes on until the fault is found and nothing measurable separates the suspects any
    more, or until the time is up. A healthy fabric gets all of the time: a pass is worth
    more the longer nothing was found.
    """

    def __init__(
        self,
        topo: Topology,
        schedule: Schedule,
        settings: Settings,
        max_seconds: float,
        seed: int = 0,
    ) -> None:
        self.topo, self.settings, self.max_seconds = topo, settings, max_seconds
        self.rng = random.Random(seed)
        self._last_call = 0.0
        self._planned = 0
        self._total = len(schedule.rounds)
        self._rounds_per_s: float | None = None

    def __call__(self, records: list[Record], elapsed_s: float) -> Batch | None:
        """The next batch, or None to stop."""
        if any(r.stage > 0 for r in records):
            self._rounds_per_s = self._planned / max(1e-9, elapsed_s - self._last_call)
        self._last_call = elapsed_s
        left_s = self.max_seconds - elapsed_s
        most = math.inf if self._rounds_per_s is None else int(left_s * self._rounds_per_s)
        if left_s <= 0 or most < SHORTEST:
            return None
        batch = self._next(records)
        if batch is None:
            return None
        rounds = batch.rounds[: int(min(most, len(batch.rounds)))]
        self._planned = len(rounds)
        self._total += len(rounds)
        return Batch(rounds, batch.op)

    def _next(self, records: list[Record]) -> Batch | None:
        result = look(self.topo, records, None, self.settings, leads=True)
        if result.healthy:
            leads = [s.components[0] for s in result.leads[:LEADS]]
            return self._plan(leads, True, records)
        slow = self._slow_pairs(records)
        if slow:
            return Batch(tuple((p,) for p in slow), "alone")
        if len(result.suspects) < 2:
            return None
        return self._plan([s.components[0] for s in result.suspects], False, records)

    def _slow_pairs(self, records: list[Record]) -> list[Pair]:
        """The slowest pairs that have not run on their own yet."""
        times = pair_times(records)
        healthy = estimate_healthy(times, pair_classes(self.topo, {p for _, p in times}))
        level = collect(self.topo, times, healthy).level
        done = {r.pair for r in records if r.op == "alone"}
        if done:
            return []
        worst: dict[Pair, float] = {}
        for (_, p), v in level.items():
            if v > max(4 * healthy.spread, SHARED):
                worst[p] = max(v, worst.get(p, 0.0))
        return sorted(worst, key=lambda p: (-worst[p], p))[:ALONE]

    def _plan(self, targets: list[str], maybe_healthy: bool, records: list[Record]) -> Batch | None:
        ranks = self.topo.ranks
        measured = {r.pair for r in records if r.pair}
        ranked: dict[str, list[tuple[bool, float, float, Pair]]] = {t: [] for t in targets}
        broad: list[tuple[bool, float, Pair]] = []
        for pair in self._universe(targets, measured):
            a, b = ranks[pair[0]], ranks[pair[1]]
            if self.topo.pair_class(a, b) is None:
                continue
            # A pair that was measured already says little new about a lasting slowdown: what
            # is peculiar to it shows again.
            used = pair in measured
            broad.append((used, self.rng.random(), pair))
            crosses = self.topo.exchange_weights(a, b)
            weights = [crosses.get(t, 0.0) for t in targets]
            gain = information(weights + [0.0] * maybe_healthy) if weights else 0.0
            for target, w in zip(targets, weights, strict=True):
                if w > 0 and gain > 0:
                    ranked[target].append((used, -gain, self.rng.random(), pair))
        separable = any(ranked.values())
        if not separable and not maybe_healthy:
            return None

        rounds: list[Round] = []
        count = max(ROUNDS, self._total // GROWTH)
        if separable:
            for i in range(count):
                this = Round(self.topo, ranks)
                for target in targets[i % len(targets) :] + targets[: i % len(targets)]:
                    _take(this, ranked[target], 1)
                rounds.append(this)
        if maybe_healthy:
            rounds += [Round(self.topo, ranks) for _ in range(count)]
        # Pairs from all over the fabric fill the free places. They cost no time, and they
        # catch a fault that has not shown yet.
        for this in rounds:
            _take(this, broad, self.topo.world_size)
        self.rng.shuffle(rounds)  # the end is cut off when time runs short
        return Batch(tuple(tuple(sorted(r.pairs)) for r in rounds if r.pairs))

    def _universe(self, targets: list[str], measured: set[Pair]) -> list[Pair]:
        n = self.topo.world_size
        if n * (n - 1) // 2 <= UNIVERSE:
            return list(combinations(range(n), 2))
        ranks = self.topo.ranks
        touching = {
            r
            for p in measured
            for r in p
            if any(t in self.topo.exchange_weights(ranks[p[0]], ranks[p[1]]) for t in targets)
        }
        pairs: set[Pair] = set()
        for group in (sorted(touching), range(n)):
            for a in group:
                for _ in range(max(2, UNIVERSE // 2 // max(1, len(group)))):
                    b = self.rng.randrange(n)
                    if a != b:
                        pairs.add((min(a, b), max(a, b)))
        return sorted(pairs)


def _take(into: Round, queue: list[tuple], most: int) -> None:
    """Add up to `most` pairs that fit, best first, and mark them as used."""
    queue.sort()
    for i, entry in enumerate(queue):
        if most == 0 or into.full:
            break
        if into.add(entry[-1]):
            queue[i] = (True, *entry[1:])
            most -= 1


def information(weights: Sequence[float]) -> float:
    """What one look at a pair tells about which of the hypotheses holds, in nats.

    `weights[i]` is the chance that the pair is slow if hypothesis i is true. All
    hypotheses count as equally likely. This is the mutual information between the
    hypothesis and whether the pair is slow.
    """

    def entropy(p: float) -> float:
        return 0.0 if p <= 0 or p >= 1 else -p * math.log(p) - (1 - p) * math.log(1 - p)

    mean = sum(weights) / len(weights)
    return max(0.0, entropy(mean) - sum(map(entropy, weights)) / len(weights))
