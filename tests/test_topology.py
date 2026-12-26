from fabricready import presets
from fabricready.topology import Topology


def test_presets_build_and_round_trip_yaml() -> None:
    for name in presets.PRESETS:
        topo = presets.build(name, nodes=2, gpus_per_node=2)
        again = Topology.from_yaml(topo.to_yaml())
        assert again.to_dict() == topo.to_dict()
        assert again.world_size == 4
        assert again.references, name


def test_pair_classes() -> None:
    rail = presets.rail_optimised(nodes=2, gpus_per_node=4, spines=2)
    assert rail.pair_class("n0-gpu1", "n0-gpu2") == "intra-node"
    assert rail.pair_class("n0-gpu1", "n1-gpu1") == "same-leaf"
    assert rail.pair_class("n0-gpu1", "n1-gpu2") == "cross-leaf"
    tree = presets.fat_tree(nodes=4, gpus_per_node=2, nodes_per_leaf=2)
    assert tree.pair_class("n0-gpu0", "n1-gpu1") == "same-leaf"
    assert tree.pair_class("n0-gpu0", "n2-gpu0") == "cross-leaf"


def test_rail_only_has_no_direct_cross_rail_route() -> None:
    topo = presets.rail_only(nodes=2, gpus_per_node=4)
    assert topo.pair_class("n0-gpu1", "n1-gpu2") is None
    assert topo.path_weights("n0-gpu1", "n1-gpu2") == {}


def test_rank_order_follows_the_file_past_ten_nodes() -> None:
    ranks = presets.rail_optimised(nodes=12, gpus_per_node=2).ranks
    assert ranks[4] == "n2-gpu0"
    assert ranks[20] == "n10-gpu0"


def test_path_weights_split_over_equal_cost_paths() -> None:
    topo = presets.rail_optimised(nodes=4, gpus_per_node=4, spines=4)
    w = topo.path_weights("n0-gpu0", "n1-gpu1")
    assert w["n0-nic0--leaf0"] == w["leaf0"] == w["leaf0:uplinks"] == 1.0
    assert w["spine2"] == w["leaf0--spine2-0"] == 0.25
    assert "leaf2" not in w
    assert w["n0-gpu0--n0-nic0"] == 1.0
