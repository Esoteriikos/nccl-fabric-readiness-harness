"""Prints the README's cluster table from what scripts/cluster-row.sh wrote.

python scripts/cluster_table.py results/cluster/healthy results/cluster/nic-half=n1-nic2 ...

The first row is the healthy one that nccl-tests is compared with. `=<component>` names what
was broken, so that the last column can say how often the tool blamed it.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from statistics import median

HEADER = (
    "| Fault | Static check finds it | all_reduce_perf | This tool finds it"
    " | Right component first | Test length | Hardware | Commit |"
)


def bandwidth(path: Path) -> float:
    """Average bus bandwidth, from the last line of an nccl-tests run."""
    found = re.search(r"Avg bus bandwidth\s*:\s*([\d.]+)", path.read_text(encoding="utf-8"))
    if not found:
        raise ValueError(f"{path} has no average bus bandwidth; did all_reduce_perf finish?")
    return float(found[1])


def row(folder: Path, broken: str | None, healthy_gbps: float) -> str:
    pairs = (line.split(" ", 1) for line in (folder / "about.txt").read_text().splitlines())
    about = dict(pairs)
    reports = [json.loads(p.read_text()) for p in sorted(folder.glob("report-*.json"))]
    n = len(reports)
    # The network verdict alone: `verdict` also fails on what the static check found.
    found = [r for r in reports if r["symptom"] or any(r["evidence"].values())]
    first = [r["suspects"][0]["components"] if r["suspects"] else [] for r in found]
    static = [
        line
        for line in (folder / "static.txt").read_text().splitlines()
        if line and line != "no problems" and not line.startswith("srun:")
    ]
    gbps = bandwidth(folder / "nccl-tests.txt")
    cells = [
        folder.name,
        "yes" if static else "no",
        f"{gbps:.1f} GB/s, {gbps / healthy_gbps - 1:+.0%}",
        f"{len(found)} of {n}",
        f"{sum(broken in names for names in first)} of {n}" if broken else "",
        f"{median(r['duration_s'] for r in reports):.1f} s",
        f"{about['nodes']} nodes of {about['gpus_per_node']} {about['gpu']}",
        about["commit"],
    ]
    return "| " + " | ".join(cells) + " |"


def main(args: list[str]) -> None:
    print(HEADER)
    print("|" + "---|" * (HEADER.count("|") - 1))
    healthy = bandwidth(Path(args[0].partition("=")[0]) / "nccl-tests.txt")
    for arg in args:
        folder, _, broken = arg.partition("=")
        print(row(Path(folder), broken or None, healthy))


if __name__ == "__main__":
    main(sys.argv[1:])
