"""Extract roads and trails for the study bbox from Overture Maps (OpenStreetMap-derived).

Reads only the parquet row groups whose bbox statistics intersect the study area.
Output: data/interim/roads.parquet  (GeoParquet, EPSG:4326) with columns
  class, subclass, surface (first road_surface value), access (first access_restrictions type),
  flags, geometry
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyarrow.parquet as pq
import s3fs
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, INTERIM, RAW  # noqa: E402

W, S, E, N = CFG["bbox_lonlat"]
# The study area falls in five of the release's 128 segment files; scripts/06a_fetch_overture.sh
# downloads them (they are found by checking row-group bbox statistics).
LOCAL = RAW / "overture_files"
files = sorted(str(p) for p in LOCAL.glob("*.parquet"))
fs = None
print(len(files), "local files")
COLS = ["id", "subtype", "class", "subclass", "road_surface", "access_restrictions", "road_flags", "geometry"]
outdir = RAW / "overture"
outdir.mkdir(parents=True, exist_ok=True)


def stats_idx(md, name):
    rg = md.row_group(0)
    for i in range(rg.num_columns):
        if rg.column(i).path_in_schema == name:
            return i


def first_value(lst, key="value"):
    if lst is None or len(lst) == 0:
        return None
    v = lst[0].get(key)
    return v


MOTOR = {"motor_vehicle", "vehicle", "car", "motorcar"}


def access_flags(rules):
    """(car_denied, foot_denied) from Overture access_restrictions, ignoring one-way (heading)
    and time-limited rules. 'denied ... using to_deliver/as_customer' counts as not denied."""
    if rules is None or len(rules) == 0:
        return False, False
    car_den = foot_den = car_ok = foot_ok = False
    for a in rules:
        w = a.get("when") or {}
        if w.get("heading") or w.get("during"):
            continue
        modes = set([] if w.get("mode") is None else list(w.get("mode")))
        using = [] if w.get("using") is None else list(w.get("using"))
        at = a.get("access_type")
        if at == "denied" and not using:
            if not modes or modes & MOTOR:
                car_den = True
            if not modes or "foot" in modes:
                foot_den = True
        elif at in ("allowed", "designated"):
            if modes & MOTOR:
                car_ok = True
            if "foot" in modes:
                foot_ok = True
    return car_den and not car_ok, foot_den and not foot_ok


def process(f):
    dest = outdir / (Path(f).name.split("-c000")[0] + ".parquet")
    if dest.exists() and dest.stat().st_size > 2000:
        return dest
    pf = pq.ParquetFile(f)
    md = pf.metadata
    ix = {k: stats_idx(md, f"bbox.{k}") for k in ("xmin", "xmax", "ymin", "ymax")}
    keep = []
    for g in range(md.num_row_groups):
        rg = md.row_group(g)
        st = {k: rg.column(i).statistics for k, i in ix.items()}
        if st["xmin"] is None:
            continue
        if st["xmin"].min > E or st["xmax"].max < W or st["ymin"].min > N or st["ymax"].max < S:
            continue
        keep.append(g)
    if not keep:
        pd.DataFrame(columns=["class"]).to_parquet(dest)
        return dest
    tab = pf.read_row_groups(keep, columns=COLS + ["bbox"])
    df = tab.to_pandas()
    b = pd.json_normalize(df.pop("bbox"))
    m = (b.xmax.values >= W) & (b.xmin.values <= E) & (b.ymax.values >= S) & (b.ymin.values <= N) & \
        (df.subtype.values == "road")
    df = df[m].copy()
    df["surface"] = [first_value(x) for x in df.road_surface]
    flags = [access_flags(x) for x in df.access_restrictions]
    df["car_denied"] = [f[0] for f in flags]
    df["foot_denied"] = [f[1] for f in flags]

    def _list(v):
        return [] if v is None else list(v)

    df["flags"] = [",".join(sorted({v for e in x for v in _list(e.get("values"))})) if x is not None else ""
                   for x in df.road_flags]
    df = df.drop(columns=["road_surface", "access_restrictions", "road_flags", "subtype"])
    df["geometry"] = shapely.from_wkb(df.geometry.values)
    gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326").to_parquet(dest)
    print(Path(f).name[:10], "row groups", len(keep), "kept", len(df), flush=True)
    return dest


# without the full downloads, use the study-area extracts already in data/raw/overture/ (e.g. from the data zip)
parts = [process(f) for f in files] if files else sorted(outdir.glob("*.parquet"))

gdfs = [gpd.read_parquet(p) for p in parts if pq.ParquetFile(p).metadata.num_rows > 0]
roads = pd.concat(gdfs, ignore_index=True)
roads = gpd.GeoDataFrame(roads, geometry="geometry", crs="EPSG:4326")
roads.to_parquet(INTERIM / "roads.parquet")
print(roads["class"].value_counts().to_string())
print(roads.surface.value_counts().head(20).to_string())
print(pd.crosstab(roads["class"], roads.car_denied).to_string())
