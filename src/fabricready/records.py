"""The row the runner records for every operation, and how it is stored."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Record:
    op: str  # "allreduce" | "alltoall" | "p2p"
    size_bytes: int  # per-rank buffer size for collectives, message size for p2p
    repeat: int
    src: int | None  # rank, None for a whole-collective row
    dst: int | None
    time_us: float
    algbw_gbps: float  # bytes moved by this row / time, in GB/s
    busbw_gbps: float  # nccl-tests bus bandwidth; equals algbw for p2p rows

    @property
    def pair(self) -> tuple[int, int] | None:
        if self.src is None or self.dst is None:
            return None
        return (self.src, self.dst)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def busbw_factor(op: str, world_size: int) -> float:
    """nccl-tests convention: bus bandwidth relative to algorithm bandwidth."""
    n = world_size
    if op == "allreduce":
        return 2.0 * (n - 1) / n
    if op == "alltoall":
        return (n - 1) / n
    return 1.0


def write_records(records: list[Record], path: str | Path) -> None:
    path = Path(path)
    if path.suffix == ".csv":
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(Record.__dataclass_fields__))
            writer.writeheader()
            for r in records:
                writer.writerow(r.to_dict())
    else:
        path.write_text(json.dumps([r.to_dict() for r in records], indent=1), encoding="utf-8")


def read_records(path: str | Path) -> list[Record]:
    path = Path(path)
    if path.suffix == ".csv":
        with path.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
    else:
        rows = json.loads(path.read_text(encoding="utf-8"))
    out: list[Record] = []
    for row in rows:
        out.append(
            Record(
                op=row["op"],
                size_bytes=int(row["size_bytes"]),
                repeat=int(row["repeat"]),
                src=None if row["src"] in (None, "", "None") else int(row["src"]),
                dst=None if row["dst"] in (None, "", "None") else int(row["dst"]),
                time_us=float(row["time_us"]),
                algbw_gbps=float(row["algbw_gbps"]),
                busbw_gbps=float(row["busbw_gbps"]),
            )
        )
    return out
