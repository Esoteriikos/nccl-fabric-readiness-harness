"""The test schedule: which collectives, which rank pairs, and in what order.

Pair tests are packed into rounds of pairs that run at the same time without getting in
each other's way. The rules are in `Round.add`.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from itertools import combinations
from typing import Any

from fabricready.topology import Topology

KIB = 1024
MIB = 1024 * KIB

Pair = tuple[int, int]
CLASSES = ("intra-node", "same-leaf", "cross-leaf")


@dataclass(frozen=True)
class PairSize:
    bytes: int
    train: int  # exchanges per timed sample


@dataclass(frozen=True)
class Schedule:
    rounds: tuple[tuple[Pair, ...], ...]
    pair_sizes: tuple[PairSize, ...]
    repeats: int
    allreduce_sizes: tuple[int, ...]
    alltoall_sizes: tuple[int, ...]
    collective_repeats: int

    @property
    def pairs(self) -> list[Pair]:
        return sorted(p for r in self.rounds for p in r)

    def describe(self) -> dict[str, Any]:
        d = asdict(self)
        d["rounds"] = len(self.rounds)
        d["pairs"] = len(self.pairs)
        return d


def candidate_pairs(topo: Topology, degree: dict[str, int], seed: int) -> dict[str, list[Pair]]:
    """Rank pairs by class: all of them, or on a large fabric a few times what is needed."""
    ranks = topo.ranks
    n = len(ranks)
    found: dict[str, set[Pair]] = {c: set() for c in CLASSES}
    if n <= ENUMERATED:
        for i, j in combinations(range(n), 2):
            cls = topo.pair_class(ranks[i], ranks[j])
            if cls is not None:
                found[cls].add((i, j))
        return {c: sorted(pairs) for c, pairs in found.items()}
    rng = random.Random(seed)
    near: dict[tuple[str, str], list[int]] = {}
    for r, gpu in enumerate(ranks):
        near.setdefault(("intra-node", topo.gpus[gpu].node), []).append(r)
        near.setdefault(("same-leaf", topo.leaf_of(gpu)), []).append(r)
    for r, gpu in enumerate(ranks):
        pools = {
            "intra-node": near["intra-node", topo.gpus[gpu].node],
            "same-leaf": near["same-leaf", topo.leaf_of(gpu)],
            "cross-leaf": range(n),
        }
        for cls, pool in pools.items():
            for other in rng.sample(pool, min(len(pool), 4 * degree[cls] + 8)):
                if other != r and topo.pair_class(gpu, ranks[other]) == cls:
                    found[cls].add((min(r, other), max(r, other)))
    return {c: sorted(pairs) for c, pairs in found.items()}


def select_pairs(topo: Topology, degree: dict[str, int], seed: int) -> list[Pair]:
    """Seeded choice of rank pairs giving every GPU about `degree[class]` partners per class."""
    ranks = topo.ranks
    by_class = candidate_pairs(topo, degree, seed)
    rng = random.Random(seed)
    chosen: list[Pair] = []
    for cls, pairs in by_class.items():
        rng.shuffle(pairs)
        want, have = degree[cls], [0] * len(ranks)
        taken: set[Pair] = set()
        # First fill pairs where both ends need a partner, then where either does.
        for both in (True, False):
            for i, j in pairs:
                need = (have[i] < want, have[j] < want)
                if (i, j) not in taken and (all(need) if both else any(need)):
                    taken.add((i, j))
                    have[i] += 1
                    have[j] += 1
        chosen.extend(taken)
    return sorted(chosen)


ENUMERATED = 64  # GPUs up to which all pairs are looked at


class Round:
    """Pairs that can run at the same time, filled one by one."""

    def __init__(self, topo: Topology, ranks: list[str]) -> None:
        self.topo, self.ranks = topo, ranks
        self.pairs: list[Pair] = []
        self._busy: set[object] = set()
        self._network: str | None = None

    @property
    def full(self) -> bool:
        return 2 * len(self.pairs) >= len(self.ranks) - 1

    def add(self, pair: Pair) -> bool:
        """Take the pair unless it would disturb one taken before.

        Pairs share no GPU and no leaf's uplinks. Same-leaf and leaf-crossing pairs do not
        mix: a NIC cabled to the wrong leaf sends "same-leaf" traffic over the uplinks, and
        would slow the innocent pair that uses them.
        """
        if pair[0] in self._busy or pair[1] in self._busy:
            return False
        cls, leaves = self.topo.footprint(self.ranks[pair[0]], self.ranks[pair[1]])
        if cls != "intra-node":
            if self._network not in (None, cls) or not self._busy.isdisjoint(leaves):
                return False
            self._network = cls
            self._busy.update(leaves)
        self._busy.update(pair)
        self.pairs.append(pair)
        return True


PLACING = ("cross-leaf", "same-leaf", "intra-node", "")


def pack_rounds(topo: Topology, pairs: list[Pair], seed: int) -> list[tuple[Pair, ...]]:
    """Greedy packing: leaf-crossing pairs first, since they are the hardest to place."""
    ranks = topo.ranks
    pairs = pairs[:]
    random.Random(seed).shuffle(pairs)
    pairs.sort(key=lambda p: PLACING.index(topo.pair_class(ranks[p[0]], ranks[p[1]]) or ""))
    rounds: list[Round] = []
    # Nothing fits before these rounds: per GPU, per leaf and for each class of pairs.
    full: dict[object, int] = {}
    for pair in pairs:
        a, b = (ranks[r] for r in pair)
        cls, leaves = topo.footprint(a, b)
        shared: list[object] = [*pair, *leaves]
        at = max(full.get(key, 0) for key in shared)
        if cls == "same-leaf":
            at = max(at, full.setdefault(cls, len(rounds)))  # after those with leaf-crossing pairs
        while at < len(rounds) and not rounds[at].add(pair):
            at += 1
        if at == len(rounds):
            rounds.append(Round(topo, ranks))
            rounds[at].add(pair)
        for key in shared:
            if full.get(key, 0) == at:
                full[key] = at + 1
    return [tuple(sorted(r.pairs)) for r in rounds]


FIXED_DEGREE = {"intra-node": 7, "same-leaf": 8, "cross-leaf": 4}
SCREENING_DEGREE = {"intra-node": 2, "same-leaf": 2, "cross-leaf": 3}


def fixed_schedule(topo: Topology, repeats: int = 40, seed: int = 0) -> Schedule:
    """Everything decided before the start."""
    return _schedule(topo, FIXED_DEGREE, repeats, seed)


def screening_schedule(topo: Topology, repeats: int = 10, seed: int = 0) -> Schedule:
    """A first pass that crosses every component a few times and leaves pairs unused.

    Follow-up needs unused pairs. Repeating a pair only confirms what is peculiar to it.
    """
    return _schedule(topo, SCREENING_DEGREE, repeats, seed)


def _schedule(topo: Topology, degree: dict[str, int], repeats: int, seed: int) -> Schedule:
    return Schedule(
        rounds=tuple(pack_rounds(topo, select_pairs(topo, degree, seed), seed)),
        pair_sizes=(PairSize(64 * KIB, 32), PairSize(64 * MIB, 1)),
        repeats=repeats,
        allreduce_sizes=(1 * MIB, 64 * MIB, 512 * MIB),
        alltoall_sizes=(64 * MIB,),
        collective_repeats=5,
    )
