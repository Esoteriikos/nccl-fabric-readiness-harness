"""The test schedule: which collectives, which rank pairs, and in what order.

Pair tests are packed into rounds that run at the same time without getting in
each other's way: a GPU is in one pair per round, and a leaf switch carries one
leaf-crossing pair per round, so that two pairs never hash onto one uplink.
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


def select_pairs(topo: Topology, degree: dict[str, int], seed: int) -> list[Pair]:
    """Seeded choice of rank pairs giving every GPU about `degree[class]` partners per class."""
    ranks = topo.ranks
    by_class: dict[str, list[Pair]] = {c: [] for c in CLASSES}
    for i, j in combinations(range(len(ranks)), 2):
        cls = topo.pair_class(ranks[i], ranks[j])
        if cls is not None:
            by_class[cls].append((i, j))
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


def pack_rounds(topo: Topology, pairs: list[Pair], seed: int) -> list[tuple[Pair, ...]]:
    """Greedy packing of pairs into rounds under the two rules in the module docstring."""
    ranks = topo.ranks
    groups: dict[str, list[Pair]] = {c: [] for c in CLASSES}
    for i, j in pairs:
        cls = topo.pair_class(ranks[i], ranks[j])
        if cls is None:
            raise ValueError(f"no direct route between {ranks[i]} and {ranks[j]}")
        groups[cls].append((i, j))
    rng = random.Random(seed)
    rounds: list[tuple[Pair, ...]] = []
    for cls, members in groups.items():
        rng.shuffle(members)
        packed: list[tuple[set[object], list[Pair]]] = []
        for i, j in members:
            uses: set[object] = {i, j}
            if cls == "cross-leaf":
                uses |= {topo.leaf_of(ranks[i]), topo.leaf_of(ranks[j])}
            for busy, round_pairs in packed:
                if not busy & uses:
                    busy |= uses
                    round_pairs.append((i, j))
                    break
            else:
                packed.append((uses, [(i, j)]))
        rounds.extend(tuple(sorted(rp)) for _, rp in packed)
    return rounds


def default_schedule(topo: Topology, repeats: int = 20, seed: int = 0) -> Schedule:
    pairs = select_pairs(topo, {"intra-node": 7, "same-leaf": 8, "cross-leaf": 4}, seed)
    return Schedule(
        rounds=tuple(pack_rounds(topo, pairs, seed)),
        pair_sizes=(PairSize(64 * KIB, 32), PairSize(64 * MIB, 1)),
        repeats=repeats,
        allreduce_sizes=(1 * MIB, 64 * MIB, 512 * MIB),
        alltoall_sizes=(64 * MIB,),
        collective_repeats=5,
    )
