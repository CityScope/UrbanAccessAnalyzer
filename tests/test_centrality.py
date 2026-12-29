import networkx as nx
import numpy as np
import polars as pl
import pytest
import shapely

pytest.importorskip("numba")
pytest.importorskip("h3ronpy")
from UrbanAccessAnalyzer.centrality import h3_centrality, local_centrality
from UrbanAccessAnalyzer.csr_network import CsrNetwork

CRS = "EPSG:32618"
X0, Y0 = 327000.0, 4690000.0


def make_net(G, xy):
    E = list(G.edges)
    nodes = pl.DataFrame({"node_id": list(range(len(xy))), "x": xy[:, 0] + X0, "y": xy[:, 1] + Y0})
    geom = [shapely.to_wkb(shapely.LineString([tuple(xy[u] + (X0, Y0)), tuple(xy[v] + (X0, Y0))])) for u, v in E]
    edges = pl.DataFrame({"u": [u for u, v in E], "v": [v for u, v in E], "length_m": [G[u][v]["w"] for u, v in E], "geometry_wkb": geom})
    return CsrNetwork(nodes, edges, CRS)


@pytest.fixture(scope="module")
def random_net():
    rng = np.random.default_rng(1)
    n = 200
    xy = rng.uniform(0, 2000, (n, 2))
    G = nx.random_geometric_graph(n, 0.14, pos={i: tuple(xy[i] / 2000) for i in range(n)}, seed=1)
    for u, v in G.edges:
        G[u][v]["w"] = float(np.hypot(*(xy[u] - xy[v])) + 5)
    return G, make_net(G, xy)


def ones(net):
    return np.ones(net.n)


def test_with_unit_masses_the_unbounded_betweenness_is_the_classic_one(random_net, monkeypatch):
    import UrbanAccessAnalyzer.centrality as C

    G, net = random_net
    monkeypatch.setattr(C, "node_mass", ones)
    ref = nx.betweenness_centrality(G, weight="w", normalized=False)
    raw = local_centrality(net, 1e9, normalize=False)["betweenness"]
    assert np.allclose(raw, [ref[i] for i in range(net.n)], atol=1e-6)


@pytest.mark.parametrize("radius", [300.0, 700.0])
def test_harmonic_and_length_within_a_radius_match_dijkstra(random_net, radius):
    G, net = random_net
    from UrbanAccessAnalyzer.centrality import node_mass

    m = node_mass(net)
    got = local_centrality(net, radius)
    for s in range(0, net.n, 17):
        d = nx.single_source_dijkstra_path_length(G, s, cutoff=radius, weight="w")
        length = sum(m[j] for j in d)
        harm = m[s] / 50.0 + sum(m[j] / max(x, 50.0) for j, x in d.items() if j != s)
        assert got["length"][s] == pytest.approx(length, rel=1e-6)
        assert got["harmonic"][s] == pytest.approx(radius * harm / length, rel=1e-5)


def test_betweenness_is_a_share_between_0_and_1(random_net):
    _, net = random_net
    b = local_centrality(net, 600.0)["betweenness"]
    assert np.nanmin(b) >= 0 and np.nanmax(b) <= 1 + 1e-9 and np.nanmax(b) > 0.01


def test_a_path_graph_centre_carries_the_most_pairs():
    G = nx.path_graph(7)
    for u, v in G.edges:
        G[u][v]["w"] = 100.0
    xy = np.column_stack([np.arange(7) * 100.0, np.zeros(7)])
    r = local_centrality(make_net(G, xy), 1e9)
    assert r["betweenness"].argmax() == 3 and r["betweenness"][0] == 0 and r["length"][3] == pytest.approx(600.0)


def test_subdividing_the_streets_does_not_change_the_values():
    """The same streets mapped with twice the nodes give about the same centrality (what makes networks of different detail comparable)."""
    n, step, R = 61, 60.0, 1000.0
    G1 = nx.path_graph(n)
    for u, v in G1.edges:
        G1[u][v]["w"] = step
    G2 = nx.path_graph(2 * n - 1)
    for u, v in G2.edges:
        G2[u][v]["w"] = step / 2
    a = local_centrality(make_net(G1, np.column_stack([np.arange(n) * step, np.zeros(n)])), R)
    b = local_centrality(make_net(G2, np.column_stack([np.arange(2 * n - 1) * step / 2, np.zeros(2 * n - 1)])), R)
    mid = n // 2
    assert b["betweenness"][2 * mid] == pytest.approx(a["betweenness"][mid], rel=0.12)
    assert b["harmonic"][2 * mid] == pytest.approx(a["harmonic"][mid], rel=0.05)
    assert b["length"][2 * mid] == pytest.approx(a["length"][mid], rel=0.03)


def test_a_smaller_radius_never_sees_more_street(random_net):
    _, net = random_net
    small, big = local_centrality(net, 400.0), local_centrality(net, 800.0)
    assert (small["length"] <= big["length"] + 1e-9).all()


def test_sampled_betweenness_is_unbiased_in_total(random_net):
    _, net = random_net
    exact = local_centrality(net, 800.0, normalize=False)["betweenness"].sum()
    est = np.mean([np.nansum(local_centrality(net, 800.0, sample=60, seed=s, normalize=False)["betweenness"]) for s in range(8)])
    assert est == pytest.approx(exact, rel=0.15)


def test_nodes_a_hair_apart_do_not_blow_up_the_harmonic_sum():
    G = nx.path_graph(4)
    for u, v in G.edges:
        G[u][v]["w"] = 100.0
    G[1][2]["w"] = 0.001      # two nodes of the same place
    xy = np.column_stack([np.array([0.0, 100.0, 100.001, 200.0]), np.zeros(4)])
    h = local_centrality(make_net(G, xy), 1e9, normalize=False)["harmonic"]
    assert h.max() < 400        # a 1 mm pair counts as 1 m away: mass 50 / 1 m, not mass 50 / 0.001 m


def test_cells_take_the_best_node_and_fill_from_the_nearest(random_net):
    _, net = random_net
    df = h3_centrality(net, resolution=9, radii=(500.0,), measures=("betweenness", "length"), fill_m=0)
    assert set(df.columns) == {"h3_cell", "betweenness_500m", "length_500m"} and df["h3_cell"].n_unique() == len(df)
    one = local_centrality(net, 500.0)
    assert df["betweenness_500m"].max() == pytest.approx(np.nanmax(one["betweenness"]))     # the best node of its cell
    import h3
    first = df["h3_cell"][0]
    nbr = [c for c in h3.grid_disk(first, 2) if c not in set(df["h3_cell"].to_list())][:3]
    out = h3_centrality(net, resolution=9, radii=(500.0,), measures=("betweenness",), cells=[first] + nbr, fill_m=0)
    assert out["betweenness_500m"][1:].is_nan().all()      # cells with no node stay empty without the fill
    out = h3_centrality(net, resolution=9, radii=(500.0,), measures=("betweenness",), cells=[first] + nbr, fill_m=2000)
    assert out["betweenness_500m"].is_not_nan().all()     # and take the nearest node's value with it


def test_unknown_measure_is_refused(random_net):
    _, net = random_net
    with pytest.raises(ValueError):
        h3_centrality(net, measures=("pagerank",))


def test_intersections_within_a_radius_count_the_nodes_with_three_edges(random_net):
    G, net = random_net
    got = local_centrality(net, 400.0)["nodes"]
    for s in range(0, net.n, 13):
        d = nx.single_source_dijkstra_path_length(G, s, cutoff=400.0, weight="w")
        assert got[s] == sum(1 for j in d if G.degree(j) >= 3)
