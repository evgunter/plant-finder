"""Render a self-hosted basemap for the map page (the page cannot load web map tiles).

Web Mercator image chunks of 2 x 2 degrees at ~150 m/pixel (zoom-10 equivalent) plus one
overview image: hillshade, public land tinted by manager, water, roads (paved / dirt / tracks /
trails). Output: outputs/map/base/*.jpg and base_index.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import rasterio
import shapely
from PIL import Image, ImageDraw
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CRS, INTERIM, OUT, RAW, grid_transform  # noqa: E402

OUTD = OUT / "map" / "base"
OUTD.mkdir(parents=True, exist_ok=True)
R = 6378137.0
PX = 152.874 * 1.0          # metres (mercator) per pixel ~ zoom 10


def merc(lon, lat):
    x = np.radians(lon) * R
    y = R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))
    return x, y


# --------------------------------------------------------------- extent: the 8-hour area
drive = rasterio.open(INTERIM / "access" / "drive_hours.tif")
d = drive.read(1)
ok = np.isfinite(d) & (d <= 8.6)
rows, cols = np.nonzero(ok)
xs, ys = rasterio.transform.xy(drive.transform, [rows.min(), rows.max()], [cols.min(), cols.max()])
from pyproj import Transformer  # noqa: E402
tt = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
corners = [tt.transform(x, y) for x in (xs[0], xs[1]) for y in (ys[0], ys[1])]
W = math.floor(min(c[0] for c in corners))
E = math.ceil(max(c[0] for c in corners))
S = math.floor(min(c[1] for c in corners))
N = math.ceil(max(c[1] for c in corners))
W, S = W - (W % 2), S - (S % 2)
print("basemap extent", W, S, E, N)

PUBLIC = {2: (245, 228, 160), 3: (206, 228, 188), 4: (217, 204, 232), 5: (205, 224, 234), 6: (196, 226, 208),
          7: (196, 226, 208), 8: (226, 211, 190), 9: (236, 200, 200), 10: (214, 226, 236), 11: (220, 220, 220)}
LAND = (243, 239, 230)
WATER = (178, 206, 226)
DEV = (225, 222, 218)


def warp_grid(path, dst_tf, w, h, resampling, dtype="float32", src_band=1):
    out = np.full((h, w), np.nan if dtype == "float32" else 0, dtype)
    with rasterio.open(path) as s:
        reproject(rasterio.band(s, src_band), out, dst_transform=dst_tf, dst_crs="EPSG:3857",
                  resampling=resampling, dst_nodata=np.nan if dtype == "float32" else 0)
    return out


DEM_TILES = sorted((RAW / "dem").glob("USGS_1_*.tif"))


def dem_for(dst_tf, w, h, lon0, lat0, lon1, lat1):
    out = np.full((h, w), np.nan, np.float32)
    for t in DEM_TILES:
        n = t.stem.split("_")[-1]
        top, west = int(n[1:3]), -int(n[4:7])
        if west > lon1 or west + 1 < lon0 or top < lat0 or top - 1 > lat1:
            continue
        tmp = np.full((h, w), np.nan, np.float32)
        with rasterio.open(t) as s:
            reproject(rasterio.band(s, 1), tmp, dst_transform=dst_tf, dst_crs="EPSG:3857",
                      resampling=Resampling.average, dst_nodata=np.nan)
        m = np.isfinite(tmp)
        out[m] = tmp[m]
    return out


def hillshade(z, px_ground):
    z = np.nan_to_num(z, nan=0.0)
    gy, gx = np.gradient(z, px_ground)
    slope = np.arctan(np.hypot(gx, gy) * 1.6)
    aspect = np.arctan2(-gx, gy)
    az, alt = np.radians(315), np.radians(45)
    hs = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    return np.clip(hs, 0, 1)


# --------------------------------------------------------------- roads (lon/lat), filtered once
print("loading roads", flush=True)
pf = pq.ParquetFile(INTERIM / "roads.parquet")
STY = []          # (class key, geometry array)
keep_cls = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "track", "path", "bridleway",
            "footway"}
geoms, kinds = [], []
for b in pf.iter_batches(batch_size=500_000, columns=["class", "subclass", "surface", "car_denied", "geometry"]):
    df = b.to_pandas()
    df = df[df["class"].isin(keep_cls) & ~df.subclass.isin(["sidewalk", "crosswalk"])]
    g = shapely.from_wkb(df.geometry.values)
    cls = df["class"].values
    unp = df.surface.isin(["unpaved", "gravel", "dirt", "compacted", "fine_gravel", "ground"]).values
    den = df.car_denied.astype(bool).values
    k = np.where(np.isin(cls, ["motorway", "trunk"]), 0,
        np.where(np.isin(cls, ["primary", "secondary"]), 1,
        np.where(np.isin(cls, ["tertiary", "unclassified"]) & ~unp & ~den, 2,
        np.where(np.isin(cls, ["tertiary", "unclassified"]) & unp & ~den, 3,
        np.where(cls == "track", 4, 5)))))
    geoms.append(g)
    kinds.append(k)
geoms = np.concatenate(geoms)
kinds = np.concatenate(kinds)
bounds = shapely.bounds(geoms)
print("road lines", len(geoms), flush=True)
# colour, width, alpha, dash period (px; 0 = solid)
STYLE = {0: ((196, 78, 40), 2, 0.95, 0), 1: ((222, 138, 58), 1, 0.95, 0), 2: ((128, 128, 128), 1, 0.75, 0),
         3: ((140, 88, 36), 1, 0.95, 3), 4: ((140, 112, 80), 1, 0.7, 2), 5: ((176, 52, 52), 1, 0.5, 2)}


def draw_lines(img, lon0, lat0, lon1, lat1, x0, y1):
    """Draw each road class into its own mask, then blend it over the image (dash = checker pattern)."""
    arr = np.asarray(img).astype(np.float32)
    H, W = arr.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W]
    sel = (bounds[:, 2] >= lon0) & (bounds[:, 0] <= lon1) & (bounds[:, 3] >= lat0) & (bounds[:, 1] <= lat1)
    for k in (5, 4, 3, 2, 1, 0):
        idx = np.flatnonzero(sel & (kinds == k))
        if not len(idx):
            continue
        col, wid, alpha, dash = STYLE[k]
        mask = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(mask)
        coords, gi = shapely.get_coordinates(geoms[idx], return_index=True)
        mx, my = merc(coords[:, 0], coords[:, 1])
        px = (mx - x0) / PX
        py = (y1 - my) / PX
        splits = np.flatnonzero(np.diff(gi)) + 1
        for seg_x, seg_y in zip(np.split(px, splits), np.split(py, splits)):
            if len(seg_x) >= 2:
                dr.line(list(zip(seg_x.tolist(), seg_y.tolist())), fill=255, width=wid)
        m = np.asarray(mask).astype(np.float32) / 255.0 * alpha
        if dash:
            m = m * (((xx // dash) + (yy // dash)) % 2 == 0)
        arr = arr * (1 - m[..., None]) + np.array(col, np.float32) * m[..., None]
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


agency_path = INTERIM / "land_agency.tif"
land_path = INTERIM / "env" / "ppt_log.tif"
water_path = INTERIM / "env" / "veg_water.tif"
dev_path = INTERIM / "env" / "veg_dev.tif"
index = []
ONLY = sys.argv[1:]            # optional chunk names like 36_124 to re-render just those (test mode)
for lat0 in range(S, N, 2):
    for lon0 in range(W, E, 2):
        lon1, lat1 = lon0 + 2, lat0 + 2
        if ONLY and f"{lat0}_{abs(lon0)}" not in ONLY:
            continue
        x0, y0 = merc(lon0, lat0)
        x1, y1 = merc(lon1, lat1)
        w, h = int(round((x1 - x0) / PX)), int(round((y1 - y0) / PX))
        tf = from_bounds(x0, y0, x1, y1, w, h)
        landv = warp_grid(land_path, tf, w, h, Resampling.nearest)
        if not np.isfinite(landv).any():
            continue
        ag = warp_grid(agency_path, tf, w, h, Resampling.nearest, dtype="uint8")
        wat = warp_grid(water_path, tf, w, h, Resampling.bilinear)
        dev = warp_grid(dev_path, tf, w, h, Resampling.bilinear)
        dem = dem_for(tf, w, h, lon0, lat0, lon1, lat1)
        lat_c = (lat0 + lat1) / 2
        hs = hillshade(dem, PX * math.cos(math.radians(lat_c)))
        rgb = np.zeros((h, w, 3), np.float32)
        rgb[:] = LAND
        for code, col in PUBLIC.items():
            rgb[ag == code] = col
        rgb[np.nan_to_num(dev) > 0.5] = DEV
        shade = 0.55 + 0.45 * hs[..., None] / 0.75
        rgb = np.clip(rgb * np.clip(shade, 0.45, 1.12), 0, 255)
        # LANDFIRE has no data over the ocean, where PRISM's 800 m cells can spill offshore
        waterm = ~np.isfinite(landv) | ~np.isfinite(wat) | (np.nan_to_num(wat) > 0.5)
        rgb[waterm] = WATER
        img = Image.fromarray(rgb.astype(np.uint8))
        img = draw_lines(img, lon0, lat0, lon1, lat1, x0, y1)
        name = f"b_{lat0}_{abs(lon0)}.jpg"
        img.save(OUTD / name, quality=72, optimize=True, progressive=True)
        index.append(dict(file=name, s=lat0, w=lon0, n=lat1, e=lon1))
        print(name, w, h, (OUTD / name).stat().st_size // 1024, "KB", flush=True)

if ONLY:
    sys.exit(0)
# overview: stitch chunks downsampled 6x
ox0, oy0 = merc(W, S)
ox1, oy1 = merc(E, N)
f = 6
ow, oh = int((ox1 - ox0) / PX / f), int((oy1 - oy0) / PX / f)
ov = Image.new("RGB", (ow, oh), WATER)
for it in index:
    im = Image.open(OUTD / it["file"])
    cx0, _ = merc(it["w"], it["s"])
    _, cy1 = merc(it["e"], it["n"])
    im = im.resize((max(1, im.width // f), max(1, im.height // f)), Image.LANCZOS)
    ov.paste(im, (int((cx0 - ox0) / PX / f), int((oy1 - cy1) / PX / f)))
ov.save(OUTD / "overview.jpg", quality=75, optimize=True)
json.dump(dict(chunks=index, overview=dict(file="overview.jpg", s=S, w=W, n=N, e=E)),
          open(OUTD / "base_index.json", "w"))
print("basemap done", len(index), "chunks")
