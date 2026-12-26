from fabricready import presets
from fabricready.topology import Topology


def test_presets_build_and_round_trip_yaml() -> None:
    for name in presets.PRESETS:
        topo = presets.build(name, nodes=2, gpus_per_node=2)
        again = Topology.from_yaml(topo.to_yaml())
        assert again.to_dict() == topo.to_dict()
        assert again.world_size == 4
        assert again.references, name


def test_rail_optimised_same_rail_is_one_leaf_hop() -> None:
    topo = presets.rail_optimised(nodes=2, gpus_per_node=4, spines=2)
    path = topo.path("n0-gpu1", "n1-gpu1")
    assert path is not None
    classes = [lk.link_class for lk in path]
    assert classes == ["pcie", "nic-leaf", "nic-leaf", "pcie"]
    assert topo.bottleneck_class(path) == "nic-leaf"
    cross = topo.path("n0-gpu1", "n1-gpu2")
    assert cross is not None
    assert [lk.link_class for lk in cross].count("leaf-spine") == 2


def test_rail_only_cross_rail_goes_over_nvlink() -> None:
    topo = presets.rail_only(nodes=2, gpus_per_node=4)
    path = topo.path("n0-gpu1", "n1-gpu2")
    assert path is not None
    classes = [lk.link_class for lk in path]
    assert "leaf-spine" not in classes
    assert "nvlink" in classes


def test_ecmp_choice_is_deterministic_and_spread() -> None:
    topo = presets.rail_optimised(nodes=8, gpus_per_node=4, spines=4)
    chosen = set()
    for n in range(8):
        for m in range(8):
            if n != m:
                p = topo.path(f"n{n}-gpu0", f"n{m}-gpu1")
                assert p == topo.path(f"n{n}-gpu0", f"n{m}-gpu1")
                chosen.update(lk.name for lk in p if lk.link_class == "leaf-spine")
    assert len(chosen) > 4


def test_static_check_sees_down_speed_and_cabling_only() -> None:
    topo = presets.rail_optimised(nodes=2, gpus_per_node=2, spines=1)
    assert topo.static_check() == []
    topo.links["n0-nic0--leaf0"].up = False
    topo.links["n1-nic1--leaf1"].negotiated_gbps = 25.0
    topo.rewire("n0-nic1--leaf1", "leaf1", "leaf0")
    problems = topo.static_check()
    assert any("link down" in p for p in problems)
    assert any("negotiated 25" in p for p in problems)
    assert any("plan says leaf1" in p for p in problems)
