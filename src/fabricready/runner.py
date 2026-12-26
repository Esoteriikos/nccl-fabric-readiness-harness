"""Walks a schedule and collects one record per sample."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Protocol, TypeVar

from fabricready.records import Record, merge_ranks
from fabricready.schedule import Pair, Schedule

T = TypeVar("T")
Rounds = tuple[tuple[Pair, ...], ...]


@dataclass(frozen=True)
class Batch:
    rounds: Rounds
    op: str = "pair"  # or "alone", where each round is one pair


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

    def decide(self, make: Callable[[], T]) -> T:
        """Call `make` on the first process and give its answer to all of them."""
        ...

    def elapsed_s(self) -> float:
        """Seconds since the timer was made."""
        ...


def run(
    schedule: Schedule,
    timer: Timer,
    follow_up: Callable[[list[Record], float], Batch | None] | None = None,
) -> list[Record]:
    """Collectives first, then the schedule's rounds, then follow-up batches if asked for.

    `follow_up` gets the records so far and the seconds spent on pair tests, and returns the
    batch to run next, or None to stop.
    """
    local: list[Record] = []
    collectives = [
        ("allreduce", timer.allreduce, schedule.allreduce_sizes),
        ("alltoall", timer.alltoall, schedule.alltoall_sizes),
    ]
    for op, call, sizes in collectives:
        for size in sizes:
            for repeat in range(-1, schedule.collective_repeats):
                time_us = call(size)
                if repeat >= 0:
                    local.append(Record(op, size, repeat, None, None, time_us))
    start = timer.elapsed_s()
    _pair_rounds(schedule, Batch(schedule.rounds), 0, timer, local)
    records = merge_ranks(timer.gather(local))
    stage = 0
    while follow_up is not None:
        batch = timer.decide(partial(follow_up, records, timer.elapsed_s() - start))
        if batch is None:
            break
        stage += 1
        local = []
        _pair_rounds(schedule, batch, stage, timer, local)
        records = records + merge_ranks(timer.gather(local))
    return records


def _pair_rounds(
    schedule: Schedule, batch: Batch, stage: int, timer: Timer, into: list[Record]
) -> None:
    """The whole list of rounds, over and over, so that noise is shared between pairs.

    The first pass is a warm-up and is not recorded: NCCL opens connections and registers
    buffers on first use. A pair may be in several rounds; each of its runs gets a repeat
    number of its own, because records with the same key are taken for the two ends of one
    exchange.
    """
    seen: Counter[Pair] = Counter()
    numbered = []
    for pairs in batch.rounds:
        numbered.append((pairs, {p: seen[p] * schedule.repeats for p in pairs}))
        seen.update(pairs)
    for repeat in range(-1, schedule.repeats):
        for size in schedule.pair_sizes:
            for pairs, offset in numbered:
                times = timer.exchange(pairs, size.bytes, size.train)
                if repeat >= 0:
                    into.extend(
                        Record(batch.op, size.bytes, offset[i, j] + repeat, i, j, t, stage)
                        for (i, j), t in times.items()
                    )
