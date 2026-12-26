"""One trial: inject a fault into the timing model, run the test, check the answer."""

from __future__ import annotations

import random
from dataclasses import dataclass
from functools import cache

from fabric_model import FabricModel, Fault
from fabricready import presets
from fabricready.analysis import Analysis, analyse
from fabricready.runner import run
from fabricready.schedule import Schedule, default_schedule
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
    test_seconds: float


@cache
def fabric(layout: str, nodes: int, gpus: int, repeats: int) -> tuple[Topology, Schedule]:
    topo = presets.build(layout, nodes=nodes, gpus_per_node=gpus)
    return topo, default_schedule(topo, repeats)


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
) -> tuple[Outcome, Analysis]:
    topo, schedule = fabric(layout, nodes, gpus, repeats)
    fault = make_fault(topo, case, random.Random(seed)) if case else None
    model = FabricModel(topo, [fault] if fault else [], seed)
    result = analyse(topo, run(schedule, model))
    want = fault.names() if fault else set()
    groups = [set(s.components) for s in result.suspects]
    outcome = Outcome(
        static=bool(model.inventory()),
        detected=not result.healthy,
        localised=bool(groups and want & groups[0]),
        listed=any(want & g for g in groups),
        candidates=len(set().union(*groups)) if groups else 0,
        test_seconds=model.clock_us / 1e6,
    )
    return outcome, result
