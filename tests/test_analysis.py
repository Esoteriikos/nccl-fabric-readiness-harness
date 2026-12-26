from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor

import pytest

from fabric_model import FabricModel, Fault
from fabricready.analysis import analyse
from fabricready.evidence import collect, estimate_healthy, pair_classes, pair_times
from fabricready.runner import run
from fabricready.stats import holm, hypergeometric_tail, log_mix, t_tail
from trials import Case, Outcome, fabric, trial

SEEDS = 12
HEALTHY_SEEDS = 60

# Case, then the least share of trials that must be detected and localised.
CASES = {
    "nic at half speed": (Case("degraded", "nic", 0.5), 1.0, 1.0),
    "nic at 95 % speed": (Case("degraded", "nic", 0.95), 0.9, 0.9),
    "uplink at half speed": (Case("degraded", "uplink", 0.5), 0.95, 0.9),
    "nic losing packets": (Case("intermittent", "nic", 0.1), 0.95, 0.75),
    "nic link down 20 % of the time": (Case("flapping", "nic", 0.2), 0.75, 0.75),
    "leaf uplinks half taken": (Case("oversubscribed", "leaf", 0.5), 0.95, 0.95),
    "nic cabled to the wrong leaf": (Case("miscabled_rail", "port", 0), 0.95, 0.95),
}


def _one(job: tuple[Case | None, int]) -> Outcome:
    return trial(*job)[0]


@pytest.fixture(scope="module")
def outcomes() -> dict[str, list[Outcome]]:
    names = [n for n in CASES for _ in range(SEEDS)] + ["healthy"] * HEALTHY_SEEDS
    jobs = [(CASES[n][0], seed) for n in CASES for seed in range(SEEDS)]
    jobs += [(None, 1000 + seed) for seed in range(HEALTHY_SEEDS)]
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 2) // 2)) as pool:
        results = pool.map(_one, jobs, chunksize=4)
        grouped: dict[str, list[Outcome]] = {}
        for name, outcome in zip(names, results, strict=True):
            grouped.setdefault(name, []).append(outcome)
    return grouped


@pytest.mark.parametrize("name", CASES)
def test_fault_is_detected_and_localised(outcomes, name: str) -> None:
    _, detected, localised = CASES[name]
    got = outcomes[name]
    assert sum(o.detected for o in got) / len(got) >= detected
    assert sum(o.localised for o in got) / len(got) >= localised


def test_healthy_fabrics_stay_inside_the_false_positive_budget(outcomes) -> None:
    # With a 1 % budget, more than 3 alarms in 60 runs has a chance of about 0.3 %.
    assert sum(o.detected for o in outcomes["healthy"]) <= 3


def test_tolerance_follows_how_much_healthy_pairs_differ(monkeypatch) -> None:
    monkeypatch.setattr("fabric_model.PAIR_SPREAD", 0.04)
    topo, schedule = fabric("rail-optimised", 4, 4, 10)
    results = [analyse(topo, run(schedule, FabricModel(topo, [], seed))) for seed in range(12)]
    assert all(0.02 < r.pair_spread < 0.06 for r in results)
    # Healthy pairs here often differ by more than the fixed 5 % tolerance.
    assert sum(not r.healthy for r in results) <= 1


def test_a_pair_with_few_samples_gets_more_leeway() -> None:
    topo, schedule = fabric("rail-optimised", 4, 4, 160)
    records = run(schedule, FabricModel(topo, [], seed=4))
    few = sorted({r.pair for r in records if r.pair})[:3]  # keep 10 of their 160 samples
    times = pair_times(r for r in records if r.pair not in few or r.repeat < 10)
    seen = collect(topo, times, estimate_healthy(times, pair_classes(topo, {p for _, p in times})))
    errors = {p: seen.error[64 << 20, p] for p in seen.classes}
    assert min(errors[p] for p in few) > 1.2 * max(e for p, e in errors.items() if p not in few)


def test_one_bad_uplink_is_not_blamed_on_the_whole_leaf() -> None:
    topo, schedule = fabric("rail-optimised", 4, 4, 40)
    model = FabricModel(topo, [Fault("degraded", "leaf1--spine2-0", 0.5)], seed=3)
    result = analyse(topo, run(schedule, model))
    first = result.suspects[0].components
    assert "leaf1--spine2-0" in first
    # Endpoints do not know which uplink their traffic takes, so all four stay in.
    assert all(name.startswith("leaf1--spine") for name in first)


def test_a_slow_nic_is_not_blamed_on_its_gpu_or_node() -> None:
    topo, schedule = fabric("rail-optimised", 4, 4, 10)
    model = FabricModel(topo, [Fault("degraded", "n2-nic1--leaf1", 0.8)], seed=5)
    result = analyse(topo, run(schedule, model))
    named = {name for s in result.suspects for name in s.components}
    assert "n2-nic1--leaf1" in result.suspects[0].components
    assert not named & {"n2-gpu1", "n2:nics", "leaf1"}


def test_two_leaf_fabric_names_both_ends_of_a_slow_spine_layer() -> None:
    topo, schedule = fabric("fat-tree", 4, 4, 10)
    model = FabricModel(topo, [Fault("oversubscribed", "leaf0", 0.5)], seed=0)
    result = analyse(topo, run(schedule, model))
    assert not result.healthy and not result.slow_pairs
    assert {"leaf0:uplinks", "leaf1:uplinks"} <= set(result.suspects[0].components)


def test_a_uniformly_slow_fabric_needs_the_baseline() -> None:
    topo, schedule = fabric("rail-optimised", 4, 4, 10)
    slower = [
        Fault("degraded", lk.name, 0.8) for lk in topo.links.values() if lk.link_class == "nic-leaf"
    ]
    healthy = run(schedule, FabricModel(topo, [], seed=0))
    slow = run(schedule, FabricModel(topo, slower, seed=1))
    assert analyse(topo, slow).healthy
    against = analyse(topo, slow, baseline=healthy)
    assert any("same-leaf" in line for line in against.slow_classes)
    assert against.suspects == []
    assert analyse(topo, healthy, baseline=healthy).healthy


def test_hypergeometric_tail_matches_hand_counts() -> None:
    # Drawing 2 of 4 with 2 slow: both slow in 1 of 6 draws, at least one in 5 of 6.
    assert hypergeometric_tail(2, 2, 2, 4) == pytest.approx(1 / 6)
    assert hypergeometric_tail(1, 2, 2, 4) == pytest.approx(5 / 6)
    assert hypergeometric_tail(0, 2, 2, 4) == 1.0
    assert math.isclose(hypergeometric_tail(3, 3, 5, 10), 10 / 120)


def test_holm_steps_down_and_stops_at_the_first_failure() -> None:
    tests = [(0.02, "c"), (0.001, "a"), (0.012, "b"), (0.9, "d")]
    assert holm(tests, 0.05) == ["a", "b", "c"]
    assert holm(tests, 0.01) == ["a"]


def test_t_tail_matches_tables() -> None:
    assert t_tail(2.228, 10) == pytest.approx(0.025, rel=0.02)
    assert t_tail(3.850, 20) == pytest.approx(0.0005, rel=0.02)
    assert t_tail(-2.228, 10) == pytest.approx(0.975, rel=0.02)


def test_log_mix_survives_very_unlikely_terms() -> None:
    assert log_mix(0.25, math.log(4), math.log(8)) == pytest.approx(math.log(7))
    assert log_mix(1.0, -5000.0, 0.0) == -5000.0
    assert log_mix(0.5, -5000.0, -6000.0) == pytest.approx(-5000 + math.log(0.5))
