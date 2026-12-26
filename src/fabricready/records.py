"""What a run measures, and the file it is saved to."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

FORMAT = 1


@dataclass(frozen=True)
class Record:
    """One timed sample. `src` and `dst` are None for a collective."""

    op: str  # "allreduce", "alltoall", "pair", or "alone" for a pair with the fabric to itself
    size_bytes: int
    repeat: int
    src: int | None
    dst: int | None
    time_us: float  # slowest participant; per exchange for pair tests
    stage: int = 0  # 0 for the first pass, then 1, 2, ... for follow-up batches

    @property
    def pair(self) -> tuple[int, int] | None:
        return None if self.src is None or self.dst is None else (self.src, self.dst)


def bus_bandwidth(op: str, size_bytes: int, time_us: float, world_size: int) -> float:
    """GB/s, with the nccl-tests definition of bus bandwidth for collectives.

    For a pair it is the rate in each direction.
    """
    n = world_size
    factor = {"allreduce": 2 * (n - 1) / n, "alltoall": (n - 1) / n}.get(op, 1.0)
    return size_bytes / time_us / 1e3 * factor


def merge_ranks(per_rank: list[list[Record]]) -> list[Record]:
    """Combine what each rank timed: the slowest rank decides how long a sample took."""
    slowest: dict[tuple[Any, ...], Record] = {}
    for records in per_rank:
        for r in records:
            key = (r.stage, r.op, r.size_bytes, r.repeat, r.src, r.dst)
            if key not in slowest or r.time_us > slowest[key].time_us:
                slowest[key] = r
    return list(slowest.values())


@dataclass
class Run:
    """A recorded run: the samples plus what is needed to analyse them later."""

    topology: dict[str, Any]
    records: list[Record]
    schedule: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    inventory: list[str] = field(default_factory=list)  # static check problems
    duration_s: float = 0.0

    def save(self, path: str | Path) -> None:
        d = asdict(self)
        columns = list(Record.__dataclass_fields__)
        d["records"] = {
            "columns": columns,
            "rows": [[getattr(r, c) for c in columns] for r in self.records],
        }
        Path(path).write_text(json.dumps({"format": FORMAT, **d}), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Run:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.pop("format", None) != FORMAT:
            raise ValueError(f"{path} is not a fabricready run file of format {FORMAT}")
        table = d.pop("records")
        rows = [Record(**dict(zip(table["columns"], row, strict=True))) for row in table["rows"]]
        return cls(records=rows, **d)
