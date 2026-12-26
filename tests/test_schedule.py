import pytest

from fabricready import presets
from fabricready.records import Record, Run, bus_bandwidth, merge_ranks
from fabricready.schedule import default_schedule


@pytest.mark.parametrize("name", ["small", "fat-tree", "rail-optimised", "rail-only"])
def test_rounds_do_not_share_gpus_or_uplinks(name: str) -> None:
    topo = presets.build(name)
    ranks = topo.ranks
    schedule = default_schedule(topo)
    assert len(schedule.pairs) == len(set(schedule.pairs))
    for pairs in schedule.rounds:
        gpus = [r for p in pairs for r in p]
        assert len(gpus) == len(set(gpus))
        crossing = [
            topo.leaf_of(ranks[r])
            for p in pairs
            if topo.pair_class(ranks[p[0]], ranks[p[1]]) == "cross-leaf"
            for r in p
        ]
        assert len(crossing) == len(set(crossing))


def test_every_gpu_is_tested_in_every_class_the_layout_has() -> None:
    topo = presets.rail_optimised(nodes=8, gpus_per_node=8)
    seen: dict[int, set[str | None]] = {}
    for i, j in default_schedule(topo).pairs:
        cls = topo.pair_class(topo.ranks[i], topo.ranks[j])
        seen.setdefault(i, set()).add(cls)
        seen.setdefault(j, set()).add(cls)
    assert len(seen) == 64
    assert all(classes == {"intra-node", "same-leaf", "cross-leaf"} for classes in seen.values())


def test_bus_bandwidth_follows_nccl_tests() -> None:
    assert bus_bandwidth("pair", 50_000_000, 1000.0, 8) == pytest.approx(50.0)
    assert bus_bandwidth("allreduce", 50_000_000, 1000.0, 8) == pytest.approx(87.5)


def test_slowest_rank_counts() -> None:
    fast, slow = Record("pair", 1, 0, 0, 1, 5.0), Record("pair", 1, 0, 0, 1, 9.0)
    assert merge_ranks([[fast], [slow]]) == [slow]


def test_run_file_round_trip(tmp_path) -> None:
    run = Run({"name": "x"}, [Record("pair", 8, 0, 0, 1, 2.5)], {"a": 1}, {}, ["p"], 1.5)
    run.save(tmp_path / "run.json")
    assert Run.load(tmp_path / "run.json") == run
