"""The short test schedule: which collectives, at which sizes, between whom."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from itertools import combinations

from fabricready.topology import Topology

KIB = 1024
MIB = 1024 * KIB


@dataclass(frozen=True)
class Op:
    kind: str  # "allreduce" | "alltoall" | "p2p"
    size_bytes: int
    repeats: int = 5
    pairs: tuple[tuple[int, int], ...] = ()  # p2p only, (src, dst) ranks

    def count(self) -> int:
        return self.repeats * (len(self.pairs) if self.kind == "p2p" else 1)


@dataclass
class Schedule:
    ops: list[Op] = field(default_factory=list)

    def count(self) -> int:
        return sum(op.count() for op in self.ops)

    def describe(self) -> list[str]:
        lines = []
        for op in self.ops:
            size = _human(op.size_bytes)
            if op.kind == "p2p":
                lines.append(f"p2p {size} on {len(op.pairs)} rank pairs x {op.repeats}")
            else:
                lines.append(f"{op.kind} {size} per rank x {op.repeats}")
        return lines


def _human(n: int) -> str:
    if n >= MIB:
        return f"{n / MIB:g} MiB"
    if n >= KIB:
        return f"{n / KIB:g} KiB"
    return f"{n} B"


def select_pairs(
    topo: Topology, cross_rail_per_gpu: int = 2, seed: int = 0
) -> list[tuple[int, int]]:
    """Every intra-node pair, every same-rail pair, and a seeded sample of cross-rail pairs.

    Same-rail pairs cover every NIC-to-leaf link; the cross-rail sample covers the
    leaf-to-spine links. Pairs are unordered, src < dst.
    """
    ranks = topo.ranks
    rng = random.Random(seed)
    chosen: set[tuple[int, int]] = set()
    for i, j in combinations(range(len(ranks)), 2):
        a, b = ranks[i], ranks[j]
        if topo.same_node(a, b) or topo.same_rail(a, b):
            chosen.add((i, j))
    for i, a in enumerate(ranks):
        others = [
            j
            for j, b in enumerate(ranks)
            if j != i and not topo.same_node(a, b) and not topo.same_rail(a, b)
        ]
        rng.shuffle(others)
        for j in others[:cross_rail_per_gpu]:
            chosen.add((min(i, j), max(i, j)))
    return sorted(chosen)


def default_schedule(
    topo: Topology,
    repeats: int = 5,
    cross_rail_per_gpu: int = 2,
    seed: int = 0,
    allreduce_sizes: tuple[int, ...] = (1 * MIB, 16 * MIB, 256 * MIB),
    alltoall_size: int = 4 * MIB,
    p2p_sizes: tuple[int, ...] = (64 * KIB, 64 * MIB),
) -> Schedule:
    pairs = tuple(select_pairs(topo, cross_rail_per_gpu, seed))
    ops = [Op("allreduce", s, repeats) for s in allreduce_sizes]
    ops.append(Op("alltoall", alltoall_size, repeats))
    ops.extend(Op("p2p", s, repeats, pairs) for s in p2p_sizes)
    return Schedule(ops)
