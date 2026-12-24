"""Vegetation from LANDFIRE 2025 Existing Vegetation Type (30 m), pulled chunk by chunk from
the LANDFIRE image service directly onto the 31.25 m sub-grid of the 250 m model grid.

Per 250 m cell: fraction of forest, woodland/savanna, dense shrub (chaparral, coastal scrub),
open shrub (sagebrush, desert scrub), grass/herb, sparse/rock, riparian/wet, agriculture,
developed, water, and serpentine vegetation types; plus an off-trail navigation factor
(cost multiplier relative to walking on a trail) and the dominant class.
"""
import io
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import INTERIM, NX, NY, RAW, RES, XMIN, YMAX, read_grid, session, write_grid  # noqa: E402

SUB, CH = 8, 256
FRES = RES / SUB
URL = "https://lfps.usgs.gov/arcgis/rest/services/Landfire_LF2025/LF2025_EVT_CONUS/ImageServer/exportImage"
CLASSES = ["forest", "woodland", "dense_shrub", "open_shrub", "herb", "sparse", "riparian", "ag", "dev",
           "water", "exotic_woody"]
NAV = {"forest": 2.0, "woodland": 1.6, "dense_shrub": 8.0, "open_shrub": 2.0, "herb": 1.4, "sparse": 2.5,
       "riparian": 4.0, "ag": 3.0, "dev": 1.5, "water": 30.0, "exotic_woody": 5.0}
DENSE = ("Chaparral|Coastal Scrub|Coastal Sage|Maritime|Sclerophyll|Scrub Oak|Manzanita|Ceanothus|"
         "Montane Shrubland|Mountain Mahogany|Coyote Brush|Shrub Swamp")


def lookup():
    d = pd.read_csv(RAW / "landfire" / "LF2025_EVT.csv", encoding="latin1")
    cls = {}
    for v, name, phys in zip(d.VALUE, d.EVT_NAME.astype(str), d.EVT_PHYS.astype(str)):
        if phys in ("Conifer", "Hardwood", "Conifer-Hardwood"):
            c = "woodland" if any(w in name for w in ("Woodland", "Savanna", "Open")) else "forest"
        elif phys == "Shrubland":
            c = "dense_shrub" if pd.Series([name]).str.contains(DENSE, case=False).iloc[0] else "open_shrub"
        elif phys in ("Grassland", "Exotic Herbaceous"):
            c = "herb"
        elif phys == "Sparsely Vegetated":
            c = "sparse"
        elif phys == "Riparian":
            c = "riparian"
        elif phys == "Agricultural":
            c = "ag"
        elif phys.startswith("Developed") or phys.startswith("Quarries"):
            c = "dev"
        elif phys in ("Open Water", "Snow-Ice"):
            c = "water"
        elif phys == "Exotic Tree-Shrub":
            c = "exotic_woody"
        else:
            continue
        cls[int(v)] = CLASSES.index(c) + 1
    serp = set(d.loc[d.EVT_NAME.astype(str).str.contains("Serpentine", case=False), "VALUE"].astype(int))
    lut = np.zeros(20000, np.uint8)
    for v, c in cls.items():
        if 0 <= v < 20000:
            lut[v] = c
    slut = np.zeros(20000, bool)
    for v in serp:
        if 0 <= v < 20000:
            slut[v] = True
    return lut, slut


LUT, SLUT = lookup()
NAVLUT = np.array([30.0] + [NAV[c] for c in CLASSES], np.float32)
LAND = None


def chunk(args):
    r0, c0 = args
    nr, nc = min(CH, NY - r0), min(CH, NX - c0)
    out = {k: np.full((nr, nc), np.nan, np.float32) for k in CLASSES + ["serpentine", "nav_factor", "dominant"]}
    if not LAND[r0:r0 + nr, c0:c0 + nc].any():
        return r0, c0, out
    x0, y1 = XMIN + c0 * RES, YMAX - r0 * RES
    x1, y0 = x0 + nc * RES, y1 - nr * RES
    sess = session()
    for attempt in range(6):
        try:
            r = sess.get(URL, params=dict(bbox=f"{x0},{y0},{x1},{y1}", bboxSR=3310, imageSR=3310,
                                          size=f"{nc * SUB},{nr * SUB}", format="tiff", pixelType="S16",
                                          interpolation="RSP_NearestNeighbor", noData=-9999, f="image"),
                         timeout=300)
            r.raise_for_status()
            with rasterio.open(io.BytesIO(r.content)) as s:
                evt = s.read(1).astype(np.int32)
            break
        except Exception as e:  # noqa: BLE001
            time.sleep(10 * (attempt + 1))
            if attempt == 5:
                print("FAILED", r0, c0, e, flush=True)
                return r0, c0, out
    evt = np.clip(evt, 0, 19999)
    cls = LUT[evt]
    blk = cls.reshape(nr, SUB, nc, SUB).transpose(0, 2, 1, 3).reshape(nr, nc, SUB * SUB)
    valid = (blk > 0).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        for i, k in enumerate(CLASSES):
            out[k] = np.where(valid > 0, (blk == i + 1).sum(-1) / valid, np.nan)
        sp = SLUT[evt].reshape(nr, SUB, nc, SUB).transpose(0, 2, 1, 3).reshape(nr, nc, SUB * SUB)
        out["serpentine"] = np.where(valid > 0, sp.sum(-1) / valid, np.nan)
        nav = NAVLUT[blk]
        out["nav_factor"] = np.where(valid > 0, np.percentile(np.where(blk > 0, nav, np.nan), 30, axis=-1), np.nan)
        counts = np.stack([(blk == i + 1).sum(-1) for i in range(len(CLASSES))], -1)
        out["dominant"] = np.where(valid > 0, counts.argmax(-1) + 1, np.nan)
    return r0, c0, out


def init(land):
    global LAND
    LAND = land


def main():
    V = INTERIM / "veg"
    done = [INTERIM / "env" / f"veg_{k}.tif" for k in CLASSES + ["serpentine"]] + [V / "nav_factor.tif", V / "dominant.tif"]
    if all(f.exists() for f in done):
        # the LANDFIRE image service isn't cached tile by tile; the data zip ships these layers instead
        print("vegetation layers already built (delete data/interim/veg/ to download LANDFIRE again)")
        return
    land = np.isfinite(read_grid(INTERIM / "env" / "ppt_log.tif"))
    jobs = [(r, c) for r in range(0, NY, CH) for c in range(0, NX, CH)]
    keys = CLASSES + ["serpentine", "nav_factor", "dominant"]
    full = {k: np.full((NY, NX), np.nan, np.float32) for k in keys}
    with Pool(4, initializer=init, initargs=(land,)) as p:
        for i, (r0, c0, res) in enumerate(p.imap_unordered(chunk, jobs)):
            for k, a in res.items():
                full[k][r0:r0 + a.shape[0], c0:c0 + a.shape[1]] = a
            if i % 25 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    for k in CLASSES + ["serpentine"]:
        write_grid(INTERIM / "env" / f"veg_{k}.tif", np.where(land, full[k], np.nan))
    write_grid(V / "nav_factor.tif", np.where(land, full["nav_factor"], np.nan))
    write_grid(V / "dominant.tif", np.where(land, full["dominant"], 0), dtype="uint8", nodata=0)
    print("vegetation done")


if __name__ == "__main__":
    main()
