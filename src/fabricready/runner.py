"""Walks a schedule and collects one record per sample."""

from __future__ import annotations

from typing import Protocol

from fabricready.records import Record, merge_ranks
from fabricready.schedule import Pair, Schedule


class Timer(Protocol):
    """Runs one operation and says how long it took, as seen by this process."""

    def allreduce(self, size_bytes: int) -> float: ...

    def alltoall(self, size_bytes: int) -> float: ...

    def exchange(self, pairs: tuple[Pair, ...], size_bytes: int, train: int) -> dict[Pair, float]:
        """Both ranks of every pair send and receive. Returns the pairs this process saw."""
        ...

    def gather(self, records: list[Record]) -> list[list[Record]]:
        """Every process's records, on every process."""
        ...


def run(schedule: Schedule, timer: Timer) -> list[Record]:
    """Collectives first, then pair rounds with repeats interleaved.

    The first pass over everything is a warm-up and is not recorded: NCCL opens
    connections and registers buffers on first use.
    """
    records: list[Record] = []
    collectives = [
        ("allreduce", timer.allreduce, schedule.allreduce_sizes),
        ("alltoall", timer.alltoall, schedule.alltoall_sizes),
    ]
    for op, call, sizes in collectives:
        for size in sizes:
            for repeat in range(-1, schedule.collective_repeats):
                time_us = call(size)
                if repeat >= 0:
                    records.append(Record(op, size, repeat, None, None, time_us))
    for repeat in range(-1, schedule.repeats):
        for size in schedule.pair_sizes:
            for pairs in schedule.rounds:
                times = timer.exchange(pairs, size.bytes, size.train)
                if repeat >= 0:
                    records.extend(
                        Record("pair", size.bytes, repeat, i, j, t) for (i, j), t in times.items()
                    )
    return merge_ranks(timer.gather(records))
