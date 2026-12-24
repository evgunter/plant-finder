"""Download the Overture transportation segment files whose row groups intersect the study bbox."""
import sys
from pathlib import Path

import pyarrow.parquet as pq
import s3fs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, RAW, download, session  # noqa: E402

W, S, E, N = CFG["bbox_lonlat"]
if any((RAW / "overture").glob("*.parquet")):
    # Overture deletes old releases after a few months, and a newer one would not match the extracts already made
    print("using the study-area road extracts in data/raw/overture/; delete them to fetch the latest Overture release")
    sys.exit(0)
fs = s3fs.S3FileSystem(anon=True, client_kwargs={"region_name": "us-west-2"})
rel = sorted(fs.ls("overturemaps-us-west-2/release/"))[-1]
out = RAW / "overture_files"
sess = session()
for f in fs.ls(f"{rel}/theme=transportation/type=segment/"):
    md = pq.ParquetFile(f, filesystem=fs).metadata
    names = [md.row_group(0).column(i).path_in_schema for i in range(md.row_group(0).num_columns)]
    ix = {k: names.index(f"bbox.{k}") for k in ("xmin", "xmax", "ymin", "ymax")}
    hit = False
    for g in range(md.num_row_groups):
        st = {k: md.row_group(g).column(i).statistics for k, i in ix.items()}
        if not (st["xmin"].min > E or st["xmax"].max < W or st["ymin"].min > N or st["ymax"].max < S):
            hit = True
            break
    if hit:
        url = "https://overturemaps-us-west-2.s3.amazonaws.com/" + f.split("overturemaps-us-west-2/")[1]
        print("download", Path(f).name)
        download(url, out / Path(f).name, sess)
