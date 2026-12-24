"""California outline on the 250 m grid (Calflora covers California only).

Reads the California region polygon (land part) from Overture Maps' divisions theme and writes
data/interim/ca_mask.tif (1 = California). Only the few row groups whose bounding-box statistics
overlap California are downloaded (a few MB instead of the whole 4.6 GB theme).
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio.features
import s3fs
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CRS, INTERIM, NX, NY, RAW, grid_transform, write_grid  # noqa: E402

CACHE = RAW / "overture_divisions" / "california.parquet"


def fetch():
    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})
    rel = sorted(fs.ls("overturemaps-us-west-2/release/"))[-1]
    tables = []
    for f in fs.ls(f"{rel}/theme=divisions/type=division_area/"):
        pf = pq.ParquetFile(f, filesystem=fs)
        md = pf.metadata
        names = [md.row_group(0).column(i).path_in_schema for i in range(md.num_columns)]
        ix = {n: names.index("bbox." + n) for n in ("xmin", "xmax", "ymin", "ymax")}
        ir = names.index("region")
        groups = []
        for g in range(md.num_row_groups):
            rg = md.row_group(g)
            st = {n: rg.column(i).statistics for n, i in ix.items()}
            if st["xmin"].max < -126 or st["xmax"].min > -113 or st["ymin"].max < 32 or st["ymax"].min > 43:
                continue
            sr = rg.column(ir).statistics
            if sr is not None and sr.has_min_max and not (sr.min <= "US-CA" <= sr.max):
                continue
            groups.append(g)
        if groups:
            tables.append(pf.read_row_groups(groups, columns=["geometry", "subtype", "region", "is_land"]))
    t = pa.concat_tables(tables).to_pandas()
    t = t[(t.subtype == "region") & (t.region == "US-CA")]
    geoms = [shapely.from_wkb(g) for g, land in zip(t.geometry, t.is_land) if land or land is None]
    print(f"{rel.split('/')[-1]}: {len(t)} California region polygons, {len(geoms)} land")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoSeries(geoms, crs="EPSG:4326").to_frame("geometry").to_parquet(CACHE)


if not CACHE.exists():
    fetch()
ca = gpd.read_parquet(CACHE).geometry.to_crs(CRS)
mask = rasterio.features.rasterize([(g, 1) for g in ca], out_shape=(NY, NX), transform=grid_transform(),
                                   fill=0, dtype="uint8", all_touched=True)
write_grid(INTERIM / "ca_mask.tif", mask, dtype="uint8", nodata=255)
print(f"California cells: {int(mask.sum()):,} of {NY * NX:,}")
