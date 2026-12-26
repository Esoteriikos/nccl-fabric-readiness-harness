"""One trial: inject a fault into the timing model, run the test, check the answer."""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from functools import cache

from fabric_model import FabricModel, Fault
from fabricready import presets
from fabricready.analysis import Analysis, Settings, analyse
from fabricready.follow_up import FollowUp
from fabricready.runner import run
from fabricready.schedule import Schedule, fixed_schedule, screening_schedule
from fabricready.topology import Topology


@dataclass(frozen=True)
class Case:
    """`where` picks the target at random: a "nic" link, an "uplink", a "leaf" or a "port"."""

    kind: str
    where: str
    severity: float


@dataclass(frozen=True)
class Outcome:
    static: bool  # the static check reported something
    detected: bool
    localised: bool  # the fault is in the first suspect group
    listed: bool  # the fault is in some suspect group
    candidates: int  # components named in all suspect groups
    test_seconds: float  # pair tests only, by the clock of the timing model
    planning_seconds: float = 0.0  # real time spent choosing follow-up rounds
    batches: int = 0
    unpooled: bool = False  # detected without the test on means over a component's pairs


@cache
def fabric(
    layout: str, nodes: int, gpus: int, repeats: int, screening: bool = False
) -> tuple[Topology, Schedule]:
    topo = presets.build(layout, nodes=nodes, gpus_per_node=gpus)
    return topo, (screening_schedule if screening else fixed_schedule)(topo, repeats)


def make_fault(topo: Topology, case: Case, rng: random.Random) -> Fault:
    targets = {
        "nic": [lk.name for lk in topo.links.values() if lk.link_class == "nic-leaf"],
        "uplink": [lk.name for lk in topo.links.values() if lk.link_class == "leaf-spine"],
        "leaf": [s.name for s in topo.switches.values() if s.tier == "leaf"],
        "port": sorted(topo.nics),
    }[case.where]
    return Fault(case.kind, rng.choice(targets), case.severity)


def trial(
    case: Case | None,
    seed: int,
    layout: str = "rail-optimised",
    nodes: int = 4,
    gpus: int = 4,
    repeats: int = 40,
    follow_up_seconds: float | None = None,
) -> tuple[Outcome, Analysis]:
    """A fixed schedule, or a first pass and up to `follow_up_seconds` in total."""
    adaptive = follow_up_seconds is not None
    topo, schedule = fabric(layout, nodes, gpus, repeats, adaptive)
    fault = make_fault(topo, case, random.Random(seed)) if case else None
    model = FabricModel(topo, [fault] if fault else [], seed)
    settings = Settings(sequential=adaptive)
    planning = 0.0
    planner = FollowUp(topo, schedule, settings, follow_up_seconds, seed) if adaptive else None

    def follow_up(records, elapsed_s):
        nonlocal planning
        start = time.perf_counter()
        rounds = planner(records, elapsed_s)
        planning += time.perf_counter() - start
        return rounds

    records = run(schedule, model, follow_up if adaptive else None)
    result = analyse(topo, records, settings=settings)
    want = fault.names() if fault else set()
    groups = [set(s.components) for s in result.suspects]
    outcome = Outcome(
        static=bool(model.inventory()),
        detected=not result.healthy,
        localised=bool(groups and want & groups[0]),
        listed=any(want & g for g in groups),
        candidates=len(set().union(*groups)) if groups else 0,
        test_seconds=model.pair_us / 1e6,
        planning_seconds=planning,
        batches=max(r.stage for r in records),
        unpooled=bool(result.slow_pairs or result.slow_tails or result.slow_classes),
    )
    return outcome, result
