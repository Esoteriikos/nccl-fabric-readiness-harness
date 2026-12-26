"""Turns a recorded run into a verdict, as text for people and JSON for job prologues."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from fabricready import __version__
from fabricready.analysis import Analysis, Settings, Suspect, analyse
from fabricready.records import Run
from fabricready.topology import Topology

SHOWN = 6  # lines of evidence in the text report; the JSON has all of it


@dataclass(frozen=True)
class Report:
    run: Run
    topology: Topology
    analysis: Analysis
    settings: Settings

    @property
    def passed(self) -> bool:
        return self.analysis.healthy and not self.run.inventory

    @property
    def _batches(self) -> int:
        return max((r.stage for r in self.run.records), default=0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "fabricready": __version__,
            "verdict": "pass" if self.passed else "fail",
            "topology": self.topology.name,
            "suspects": [asdict(s) for s in self.analysis.suspects],
            "symptom": self.analysis.symptom,
            "static_check": self.run.inventory,
            "evidence": {
                "slow_pairs": [asdict(s) for s in self.analysis.slow_pairs],
                "slow_components": [asdict(s) for s in self.analysis.slow_components],
                "slow_tails": [asdict(s) for s in self.analysis.slow_tails],
                "slow_classes": self.analysis.slow_classes,
            },
            "median_bus_bandwidth_gbps": self.analysis.bandwidth,
            "healthy_pair_spread": self.analysis.pair_spread,
            "notes": self.analysis.notes,
            "settings": asdict(self.settings),
            "schedule": self.run.schedule,
            "environment": self.run.environment,
            "follow_up_batches": self._batches,
            "duration_s": self.run.duration_s,
        }

    def to_text(self) -> str:
        a = self.analysis
        lines = [f"{'PASS' if self.passed else 'FAIL'}  {self.topology.name}"]
        if a.suspects:
            lines += ["", f"Suspect ({a.symptom}):", f"  {_name(a.suspects[0])}"]
            lines += [f"  or {_name(s)}" for s in a.suspects[1:]]
        elif not a.healthy:
            lines += ["", f"No single component explains it ({a.symptom or 'collectives slow'})."]
        lines += ["", "Static check:"]
        lines += [f"  {p}" for p in self.run.inventory] or ["  no problems"]
        if not a.healthy:
            lines += ["", "Evidence:"] + [f"  {line}" for line in self._evidence()]
        lines += ["", "Median bus bandwidth, GB/s:"]
        width = max((len(k) for k in map(_pretty, a.bandwidth)), default=0)
        lines += [f"  {_pretty(k):<{width}}  {v:8.1f}" for k, v in a.bandwidth.items()]
        if a.notes:
            lines += ["", "Notes:"] + [f"  {n}" for n in a.notes]
        pairs = [r for r in self.run.records if r.pair is not None]
        lines += [
            "",
            f"{len({r.pair for r in pairs})} rank pairs, {len(pairs)} samples,"
            f" {self._batches} follow-up batches, {self.run.duration_s:.1f} s",
        ]
        return "\n".join(lines)

    def _evidence(self) -> list[str]:
        a = self.analysis
        lines = list(a.slow_classes)
        lines += [
            f"{s.gpus[0]} to {s.gpus[1]}, {_size(s.size_bytes)}: {s.slowdown:.0%} slower than"
            f" its class (p={s.p_value:.1g})"
            for s in a.slow_pairs[:SHOWN]
        ]
        if len(a.slow_pairs) > SHOWN:
            lines.append(f"and {len(a.slow_pairs) - SHOWN} more slow pairs")
        if not a.slow_pairs:
            lines += [
                f"{', '.join(c.components)}, {_size(c.size_bytes)}: {c.pairs} pairs are"
                f" {c.slowdown:.1%} slower on average (p={c.p_value:.1g})"
                for c in a.slow_components[:SHOWN]
            ]
        if not (a.slow_pairs or a.slow_components):
            lines += [
                f"{t.outliers} of {t.samples} samples across {', '.join(t.components)} are more"
                f" than {t.slowdown:.0%} slow, {t.rate_elsewhere:.2%} elsewhere (p={t.p_value:.1g})"
                for t in a.slow_tails[:SHOWN]
            ]
        return lines


def build(run: Run, baseline: Run | None = None, settings: Settings | None = None) -> Report:
    settings = settings or Settings()
    topo = Topology.from_dict(run.topology)
    result = analyse(topo, run.records, baseline.records if baseline else None, settings)
    return Report(run, topo, result, settings)


def _name(s: Suspect) -> str:
    one_of = " (these cannot be told apart)" if len(s.components) > 1 else ""
    return f"{', '.join(s.components)}{one_of}: {s.slow_pairs} of {s.pairs} pairs across it slow"


def _size(n: int) -> str:
    return f"{n >> 20} MiB" if n >= 1 << 20 else f"{n >> 10} KiB"


def _pretty(key: str) -> str:
    kind, _, size = key.rpartition(" ")
    return f"{kind} {_size(int(size))}"
