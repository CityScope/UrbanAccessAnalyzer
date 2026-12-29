import numpy as np
import polars as pl
import pytest
import shapely

pytest.importorskip("h3ronpy")
from UrbanAccessAnalyzer.csr_network import CsrNetwork

CRS = "EPSG:32618"
X0, Y0 = 327000.0, 4690000.0


def line_network(n=6, step=100.0):
    nodes = pl.DataFrame({"node_id": list(range(n)), "x": [X0 + i * step for i in range(n)], "y": [Y0] * n})
    geom = [shapely.to_wkb(shapely.LineString([(X0 + i * step, Y0), (X0 + (i + 1) * step, Y0)])) for i in range(n - 1)]
    edges = pl.DataFrame({"u": list(range(n - 1)), "v": list(range(1, n)), "length_m": [step] * (n - 1), "geometry_wkb": geom})
    return CsrNetwork(nodes, edges, CRS)


def test_csr_is_undirected():
    net = line_network()
    assert net.n == 6 and len(net.adj) == 10
    assert set(net.adj[net.indptr[2]:net.indptr[3]]) == {1, 3}


def test_snap_gives_two_sources_with_offsets():
    net = line_network()
    from pyproj import Transformer
    lon, lat = Transformer.from_crs(CRS, 4326, always_xy=True).transform(X0 + 130.0, Y0 + 5.0)   # 5 m off the street, 30 m past node 1
    sn, so, ss, ok = net.snap(np.array([lat]), np.array([lon]))
    assert ok[0] and sorted(sn) == [1, 2]
    off = dict(zip(sn, so))
    assert off[1] == pytest.approx(35.0, abs=0.5) and off[2] == pytest.approx(75.0, abs=0.5)      # snap 5 m + 30 m / + 70 m


def test_edge_cell_records_cover_the_street_and_respect_the_mask():
    net = line_network()
    cells, off, ru, rv, ra, rb, rl = net.edge_cell_records(10)
    assert len(cells) >= 3 and off[-1] == len(ru) and (rb >= ra).all()
    c2, off2, *_ = net.edge_cell_records(10, edge_mask=np.array([True, False, False, False, False]))
    assert 0 < off2[-1] < off[-1]


def test_a_cell_without_a_street_walks_in_a_straight_line_to_the_nearest_one():
    import h3
    from pyproj import Transformer
    net = line_network()
    lon, lat = Transformer.from_crs(CRS, 4326, always_xy=True).transform(X0 + 130.0, Y0 + 90.0)
    c = np.uint64(int(h3.latlng_to_cell(lat, lon, 11), 16))
    y, x = h3.cell_to_latlng(f"{int(c):x}")
    cx, cy = Transformer.from_crs(4326, CRS, always_xy=True).transform(x, y)
    line = (cy - Y0) - np.sqrt(0.75) * h3.average_hexagon_edge_length(11, unit="m")   # from the border of the cell
    base = net.edge_cell_records(11)
    only = lambda metres: (lambda cells: np.where(cells == c, metres, np.where(np.isin(cells, base[0]), 0.0, -1.0)))  # noqa: E731
    cells, off, ru, rv, ra, rb, rl = net.edge_cell_records(11, max_line_m=500.0, limit=only(500.0))
    assert c not in base[0] and len(cells) == len(base[0]) + 1 and off[-1] == base[1][-1] + 1 and (np.diff(cells.astype(object)) > 0).all()
    r = off[np.flatnonzero(cells == c)[0]]
    k = int((cx - X0) // 100)
    assert (ru[r], rv[r]) == (k, k + 1)
    assert ra[r] == pytest.approx(cx - X0 - 100 * k + line, abs=1) and rl[r] - rb[r] == pytest.approx(100 * (k + 1) - (cx - X0) + line, abs=1)
    assert len(net.edge_cell_records(11, max_line_m=500.0, limit=only(20.0))[0]) == len(base[0])
    joined = net.edges_joined_to(np.arange(net.n) == 0)
    assert joined.all()                                      # one street: everything is joined to its first node
    far = np.arange(5) != k                                  # the search did not reach the nearest street: no shortcut to another one
    assert c not in net.edge_cell_records(11, edge_mask=far, max_line_m=500.0, limit=only(500.0), line_mask=joined)[0]


def test_every_cell_near_a_street_counts_and_unwanted_ones_never():
    import h3
    from pyproj import Transformer
    net = line_network()
    base = net.edge_cell_records(11)[0]
    near = net.edge_cell_records(11, max_line_m=100.0)[0]
    to = Transformer.from_crs(4326, CRS, always_xy=True).transform
    inside = np.sqrt(0.75) * h3.average_hexagon_edge_length(11, unit="m")
    line = shapely.unary_union(list(net.geom))
    around = {int(x, 16) for b in base for x in h3.grid_disk(f"{int(b):x}", 8)} - set(map(int, base))
    want = {i for i in around if line.distance(shapely.Point(*to(*h3.cell_to_latlng(f"{i:x}")[::-1]))) - inside <= 100.0}
    assert set(map(int, near)) == want | set(map(int, base))
    wet = base[: len(base) // 2]
    dry = net.edge_cell_records(11, max_line_m=100.0, limit=lambda c: np.where(np.isin(c, wet), -1.0, 0.0))[0]
    assert set(dry) == set(base) - set(wet)                   # also cells a street touches (a bridge)
