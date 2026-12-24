"""Terrain predictors on the 250 m grid, derived from the ~30 m 3DEP DEM.

Per 250 m cell (computed from 31.25 m reprojected elevation, 8x8 sub-cells):
  elev        mean elevation (m)
  slope       mean slope (deg)
  slope_p90   90th percentile slope (cliffs, talus)
  steep_frac  fraction of sub-cells steeper than 35 deg (talus / rock)
  rough       std. dev. of elevation within the cell
  northness   mean cos(aspect) * sin(slope)
  eastness    mean sin(aspect) * sin(slope)
  swness      mean cos(aspect - 202.5) * sin(slope)   (hot, dry SW faces > 0)
Then on the 250 m grid: tpi_750, tpi_3k (elevation relative to surroundings), twi (wetness).
"""
import glob
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CRS, INTERIM, NX, NY, RAW, RES, XMIN, YMAX, write_grid  # noqa: E402

SUB = 8                        # 250 m / 8 = 31.25 m
FRES = RES / SUB
CH = 256                       # chunk size in 250 m cells
HALO = 2                       # fine cells
TILES = sorted(glob.glob(str(RAW / "dem" / "USGS_1_*.tif")))
TILE_BOUNDS = {}
for t in TILES:
    with rasterio.open(t) as s:
        TILE_BOUNDS[t] = s.bounds
OUTS = ["elev", "slope", "slope_p90", "steep_frac", "rough", "northness", "eastness", "swness"]


def chunk(args):
    r0, c0 = args
    nr, nc = min(CH, NY - r0), min(CH, NX - c0)
    fx0 = XMIN + c0 * RES - HALO * FRES
    fy0 = YMAX - r0 * RES + HALO * FRES
    fw, fh = nc * SUB + 2 * HALO, nr * SUB + 2 * HALO
    dst_tf = from_origin(fx0, fy0, FRES, FRES)
    w, s, e, n = transform_bounds(CRS, "EPSG:4269", fx0, fy0 - fh * FRES, fx0 + fw * FRES, fy0)
    dem = np.full((fh, fw), np.nan, np.float32)
    hit = False
    for t, b in TILE_BOUNDS.items():
        if b.right < w or b.left > e or b.top < s or b.bottom > n:
            continue
        hit = True
        tmp = np.full((fh, fw), np.nan, np.float32)
        with rasterio.open(t) as src:
            reproject(rasterio.band(src, 1), tmp, dst_transform=dst_tf, dst_crs=CRS,
                      dst_nodata=np.nan, resampling=Resampling.bilinear)
        m = np.isfinite(tmp) & (tmp > -500)
        dem[m] = tmp[m]
    res = {k: np.full((nr, nc), np.nan, np.float32) for k in OUTS}
    if not hit or not np.isfinite(dem).any():
        return r0, c0, res
    # slope/aspect via central differences (rows go north->south)
    dzdx = (np.roll(dem, -1, 1) - np.roll(dem, 1, 1)) / (2 * FRES)
    dzdy = (np.roll(dem, 1, 0) - np.roll(dem, -1, 0)) / (2 * FRES)   # +y = north
    slope = np.degrees(np.arctan(np.hypot(dzdx, dzdy)))
    aspect = np.arctan2(-dzdx, -dzdy)          # radians, 0 = north, clockwise positive (downslope dir)
    ss = np.sin(np.radians(slope))
    north = np.cos(aspect) * ss
    east = np.sin(aspect) * ss
    sw = np.cos(aspect - np.radians(202.5)) * ss
    core = (slice(HALO, HALO + nr * SUB), slice(HALO, HALO + nc * SUB))

    def blocks(a):
        return a[core].reshape(nr, SUB, nc, SUB).transpose(0, 2, 1, 3).reshape(nr, nc, SUB * SUB)

    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore")
        E = blocks(dem)
        res["elev"] = np.nanmean(E, -1)
        res["rough"] = np.nanstd(E, -1)
        S_ = blocks(slope)
        res["slope"] = np.nanmean(S_, -1)
        res["slope_p90"] = np.nanpercentile(S_, 90, axis=-1)
        res["steep_frac"] = np.nanmean(np.where(np.isfinite(S_), S_ > 35, np.nan), -1)
        res["northness"] = np.nanmean(blocks(north), -1)
        res["eastness"] = np.nanmean(blocks(east), -1)
        res["swness"] = np.nanmean(blocks(sw), -1)
    # need at least half the sub-cells on land
    valid = np.isfinite(E).sum(-1) >= SUB * SUB // 2
    for k in OUTS:
        res[k] = np.where(valid, res[k], np.nan).astype(np.float32)
    return r0, c0, res


def main():
    jobs = [(r, c) for r in range(0, NY, CH) for c in range(0, NX, CH)]
    full = {k: np.full((NY, NX), np.nan, np.float32) for k in OUTS}
    with Pool(4) as p:
        for i, (r0, c0, res) in enumerate(p.imap_unordered(chunk, jobs)):
            for k, a in res.items():
                full[k][r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} chunks", flush=True)
    for k, a in full.items():
        write_grid(INTERIM / "env" / f"{k}.tif", a)

    # neighbourhood terrain position on the 250 m grid
    from scipy.ndimage import uniform_filter
    elev = full["elev"]
    land = np.isfinite(elev)
    e0 = np.where(land, elev, 0)
    for name, rad in (("tpi_750", 3), ("tpi_3k", 12)):
        size = 2 * rad + 1
        num = uniform_filter(e0, size)
        den = uniform_filter(land.astype(np.float32), size)
        tpi = np.where(land, elev - num / np.maximum(den, 1e-6), np.nan)
        write_grid(INTERIM / "env" / f"{name}.tif", tpi)
    print("terrain done")


if __name__ == "__main__":
    main()
