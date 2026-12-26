from dataclasses import replace
from statistics import mean

import pytest

from fabric_model import FabricModel, Fault
from fabricready import presets
from fabricready.analysis import Settings, analyse
from fabricready.follow_up import FollowUp, information
from fabricready.runner import run
from fabricready.schedule import MIB, PairSize, screening_schedule
from trials import Case, trial


def follow_up_run(faults: list[Fault], seconds: float = 2.0, seed: int = 0):
    topo = presets.build("rail-optimised", nodes=4, gpus_per_node=4)
    settings = Settings(sequential=True)
    model = FabricModel(topo, faults, seed)
    schedule = screening_schedule(topo, seed=seed)
    records = run(schedule, model, FollowUp(topo, schedule, settings, seconds, seed))
    return topo, model, records, analyse(topo, records, settings=settings)


def test_information_prefers_the_pair_that_splits_the_suspects() -> None:
    assert information([1.0, 0.0]) == pytest.approx(0.693, abs=1e-3)
    assert information([1.0, 0.0]) > information([0.75, 0.0]) > information([0.75, 0.75])
    assert information([1.0, 1.0]) == 0.0


def test_a_strong_fault_ends_the_run_early_and_a_healthy_fabric_uses_the_time() -> None:
    _, broken, _, result = follow_up_run([Fault("degraded", "n1-nic2--leaf2", 0.5)])
    assert "n1-nic2--leaf2" in result.suspects[0].components
    _, sound, _, result = follow_up_run([])
    assert result.healthy
    assert broken.pair_us < 0.8e6 < 1.7e6 < sound.pair_us < 2.2e6


def test_every_sample_of_a_repeated_pair_is_kept() -> None:
    _, _, records, _ = follow_up_run([])
    keys = {(r.stage, r.op, r.size_bytes, r.repeat, r.src, r.dst) for r in records}
    later = [r for r in records if r.stage == 1]
    assert len(keys) == len(records)
    assert any(r.repeat >= 10 for r in later)


def test_pairs_slowed_by_a_miscabled_nic_are_cleared_by_running_alone() -> None:
    topo, _, records, result = follow_up_run([Fault("miscabled_rail", "n2-nic3")], seed=32000)
    assert any(r.op == "alone" for r in records)
    assert "n2-nic3" in result.suspects[0].components
    cut = [r for r in records if r.op != "alone"]
    assert len(analyse(topo, cut, settings=Settings(sequential=True)).slow_pairs) > 0


def test_follow_up_finds_more_than_a_fixed_schedule_of_the_same_length() -> None:
    case = Case("intermittent", "nic", 0.1)
    fixed = [trial(case, seed, repeats=20)[0] for seed in range(12)]
    adaptive = [trial(case, seed, repeats=10, follow_up_seconds=0.9)[0] for seed in range(12)]
    assert mean(o.test_seconds for o in adaptive) <= 1.05 * mean(o.test_seconds for o in fixed)
    assert sum(o.localised for o in adaptive) > sum(o.localised for o in fixed)


def test_one_slow_nic_is_found_among_1024_ranks() -> None:
    topo = presets.build("rail-optimised", nodes=128, gpus_per_node=8)
    schedule = replace(screening_schedule(topo, repeats=5), pair_sizes=(PairSize(64 * MIB, 1),))
    model = FabricModel(topo, [Fault("degraded", "n77-nic6--leaf6", 0.8)], seed=2)
    settings = Settings(sequential=True)
    planner = FollowUp(topo, schedule, settings, max_seconds=60)
    result = analyse(topo, run(schedule, model, planner), settings=settings)
    assert "n77-nic6--leaf6" in result.suspects[0].components
