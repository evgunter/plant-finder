"""Land status / who manages the land, from BLM's national Surface Management Agency layer,
plus named protected areas (parks, preserves, wilderness) from Overture Maps / OpenStreetMap.

Outputs
  data/interim/sma.parquet            agency polygons (EPSG:3310)
  data/interim/land_agency.tif        agency code per 250 m cell (see AGENCY_CODES)
  data/interim/protected.parquet      named protected areas (OSM) with access tags
"""
import json
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import s3fs
import shapely
from rasterio.features import rasterize

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, CRS, INTERIM, NX, NY, RAW, grid_transform, session, write_grid  # noqa: E402

URL = "https://gis.blm.gov/arcgis/rest/services/lands/BLM_Natl_SMA_LimitedScale/MapServer/1/query"
sess = session()
AGENCY_CODES = {  # code -> (raster value, label, public access default)
    "PVT": (1, "Private", "permission needed"),
    "BLM": (2, "Bureau of Land Management", "open"),
    "USFS": (3, "National Forest", "open"),
    "NPS": (4, "National Park Service", "open (park rules)"),
    "FWS": (5, "Fish & Wildlife Service", "restricted"),
    "ST": (6, "State", "varies"),
    "LG": (7, "Local government", "varies"),
    "BIA": (8, "Tribal", "permission needed"),
    "DOD": (9, "Military", "closed"), "ARMY": (9, "Military", "closed"), "NAVY": (9, "Military", "closed"),
    "USAF": (9, "Military", "closed"), "USMC": (9, "Military", "closed"),
    "USBR": (10, "Bureau of Reclamation", "varies"),
}
OTHER = (11, "Other federal", "varies")


def get(params):
    for a in range(6):
        try:
            r = sess.post(URL, data=params, timeout=300)
            d = r.json()
            if "error" not in d:
                return d
            print("error", d["error"])
        except Exception as e:  # noqa: BLE001
            print("retry", e)
        time.sleep(10 * (a + 1))
    raise RuntimeError("SMA query failed")


def fetch_sma():
    out = RAW / "sma"
    out.mkdir(parents=True, exist_ok=True)
    idf = out / "object_ids.json"        # cached too, so a rebuild from the data zip needs no network
    if idf.exists():
        ids = json.loads(idf.read_text())
    else:
        ids = get(dict(where="ADMIN_ST IN ('CA','OR','NV') AND ADMIN_AGENCY_CODE <> 'PVT'",
                       returnIdsOnly="true", f="json"))["objectIds"]
        idf.write_text(json.dumps(ids))
    print(len(ids), "features")
    frames = []
    for i, oid in enumerate(sorted(ids)):
        f = out / f"{oid}.geojson"
        if not f.exists():
            d = get(dict(objectIds=str(oid), outFields="ADMIN_AGENCY_CODE,ADMIN_UNIT_NAME,ADMIN_UNIT_TYPE,ADMIN_ST",
                         outSR="3310", maxAllowableOffset="40", returnGeometry="true", f="geojson"))
            f.write_text(json.dumps(d))
        g = gpd.read_file(f)
        if len(g):
            frames.append(g)
        if i % 25 == 0:
            print(i, flush=True)
    g = pd.concat(frames, ignore_index=True)
    g = gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:3310")
    g.to_parquet(INTERIM / "sma.parquet")
    return g


def rasterize_sma(g):
    g = g[g.ADMIN_AGENCY_CODE != "UND"]          # undetermined: mostly water / bad rings
    g = g[g.geometry.notna()]
    g = g.set_geometry(g.geometry.make_valid())
    vals = []
    for code in g.ADMIN_AGENCY_CODE:
        vals.append(AGENCY_CODES.get(code, OTHER)[0])
    g = g.assign(val=vals)
    # paint big/general owners first, specific ones last
    g = g.sort_values("val")
    shapes = ((geom, int(v)) for geom, v in zip(g.geometry, g.val) if geom is not None)
    a = rasterize(shapes, out_shape=(NY, NX), transform=grid_transform(), fill=1, dtype="uint8")
    write_grid(INTERIM / "land_agency.tif", a, dtype="uint8", nodata=0)
    print(pd.Series(a.ravel()).value_counts().to_string())


def fetch_protected():
    """Named parks / preserves / wilderness from Overture base theme (OSM land_use)."""
    W, S, E, N = CFG["bbox_lonlat"]
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})
    rel = sorted(fs.ls("overturemaps-us-west-2/release/"))[-1]
    files = fs.ls(f"{rel}/theme=base/type=land_use/")
    frames = []
    for fpath in files:
        pf = pq.ParquetFile(fpath, filesystem=fs)
        md = pf.metadata
        names = [md.row_group(0).column(i).path_in_schema for i in range(md.row_group(0).num_columns)]
        ix = {k: names.index(f"bbox.{k}") for k in ("xmin", "xmax", "ymin", "ymax")}
        keep = []
        for gi in range(md.num_row_groups):
            st = {k: md.row_group(gi).column(i).statistics for k, i in ix.items()}
            if st["xmin"] is None:
                continue
            if st["xmin"].min > E or st["xmax"].max < W or st["ymin"].min > N or st["ymax"].max < S:
                continue
            keep.append(gi)
        if not keep:
            continue
        cols = [c for c in ("id", "subtype", "class", "names", "geometry", "bbox", "sources") if c in pf.schema_arrow.names]
        df = pf.read_row_groups(keep, columns=cols).to_pandas()
        b = pd.json_normalize(df.pop("bbox"))
        m = ((b.xmax.values >= W) & (b.xmin.values <= E) & (b.ymax.values >= S) & (b.ymin.values <= N) &
             df.subtype.isin(["protected", "park", "recreation"]).values)
        df = df[m].copy()
        if not len(df):
            continue
        df["name"] = [n.get("primary") if isinstance(n, dict) else None for n in df.names]
        df = df.drop(columns=["names", "sources"], errors="ignore")
        df["geometry"] = shapely.from_wkb(df.geometry.values)
        frames.append(gpd.GeoDataFrame(df, geometry="geometry", crs="EPSG:4326"))
        print(Path(fpath).name[:12], len(df), flush=True)
    p = pd.concat(frames, ignore_index=True)
    p = gpd.GeoDataFrame(p, geometry="geometry", crs="EPSG:4326").to_crs(CRS)
    p = p[p.geometry.geom_type.isin(["Polygon", "MultiPolygon"])]
    p["area_km2"] = p.area / 1e6
    p = p[p.area_km2 > 0.02]
    p.to_parquet(INTERIM / "protected.parquet")
    print(p["class"].value_counts().head(20).to_string())


if __name__ == "__main__":
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    if step in ("sma", "all"):
        rasterize_sma(fetch_sma())
    if step == "sma_raster":
        rasterize_sma(gpd.read_parquet(INTERIM / "sma.parquet"))
    if step == "protected" or (step == "all" and not (INTERIM / "protected.parquet").exists()):
        fetch_protected()     # Overture deletes old releases, so an existing extract is kept unless asked for
