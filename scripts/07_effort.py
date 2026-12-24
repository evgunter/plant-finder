"""Botanical survey effort: density of ALL plant records (GBIF, which includes iNaturalist
research-grade observations and herbarium specimens) on the 250 m grid.

Used two ways: (1) to draw model background points in proportion to where people look
(corrects observer bias), (2) to flag under-explored ground near good habitat.
Source: GBIF maps API vector tiles, zoom 10, ~480 m squares.
"""
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mapbox_vector_tile
import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, INTERIM, NX, NY, RAW, RES, lonlat_to_xy, session, write_grid, xy_to_rc  # noqa: E402

W, S, E, N = CFG["bbox_lonlat"]
Z = 10
SQ = 8
cache = RAW / "gbif_tiles"
cache.mkdir(parents=True, exist_ok=True)
sess = session()


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n)
    return x, y


def tile_to_lonlat(x, y, z):
    n = 2 ** z
    lon = x / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))
    return lon, lat


x0, y0 = lonlat_to_tile(W, N, Z)
x1, y1 = lonlat_to_tile(E, S, Z)
tiles = [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
print(len(tiles), "tiles")


def fetch(t):
    x, y = t
    f = cache / f"{Z}_{x}_{y}.mvt"
    if not f.exists():
        r = sess.get(f"https://api.gbif.org/v2/map/occurrence/density/{Z}/{x}/{y}.mvt",
                     params=dict(srs="EPSG:3857", taxonKey=6, bin="square", squareSize=SQ), timeout=120)
        r.raise_for_status()
        f.write_bytes(r.content)
    data = f.read_bytes()
    if not data:
        return []
    d = mapbox_vector_tile.decode(data)
    out = []
    for layer in d.values():
        ext = layer.get("extent", 4096)
        for feat in layer["features"]:
            tot = feat["properties"].get("total", 0)
            geom = feat["geometry"]
            coords = geom["coordinates"][0] if geom["type"] == "Polygon" else geom["coordinates"]
            xs = [c[0] for c in coords]
            ys = [c[1] for c in coords]
            cx, cy = (min(xs) + max(xs)) / 2 / ext, (min(ys) + max(ys)) / 2 / ext
            # mapbox_vector_tile flips y by default (y up)
            lon, lat = tile_to_lonlat(x + cx, y + 1 - cy, Z)
            out.append((lon, lat, tot))
    return out


pts = []
with ThreadPoolExecutor(4) as ex:
    for i, res in enumerate(ex.map(fetch, tiles)):
        pts += res
        if i % 200 == 0:
            print(i, len(pts), flush=True)
pts = np.array(pts)
print("squares", len(pts), "records", pts[:, 2].sum())
x, y = lonlat_to_xy(pts[:, 0], pts[:, 1])
r, c = xy_to_rc(x, y)
ok = (r >= 0) & (r < NY) & (c >= 0) & (c < NX)
grid = np.zeros((NY, NX), np.float32)
np.add.at(grid, (r[ok], c[ok]), pts[ok, 2])
# squares are ~480 m: spread each over ~2x2 cells, then express as records per km2
dens = uniform_filter(grid, 3) * 9 / (9 * (RES / 1000) ** 2)
write_grid(INTERIM / "effort_records_per_km2.tif", dens)
# smoother version (~2 km) used for background sampling
write_grid(INTERIM / "effort_smooth.tif", uniform_filter(dens, 9))
print("effort done")
