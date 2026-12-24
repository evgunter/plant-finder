"""Download USGS 3DEP 1 arc-second (~30 m) DEM tiles covering the study bbox."""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, RAW, download, session  # noqa: E402

W, S, E, N = CFG["bbox_lonlat"]
BASE = "https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/1/TIFF/current"
out = RAW / "dem"
out.mkdir(parents=True, exist_ok=True)
sess = session()

tiles = []
for top in range(int(S) + 1, int(N) + 2):           # tile named by its north edge
    for west in range(int(-W) + 1, int(-E), -1):     # named by west edge (w125 = -125..-124)
        tiles.append(f"n{top:02d}w{west:03d}")


def fetch(t):
    url = f"{BASE}/{t}/USGS_1_{t}.tif"
    dest = out / f"USGS_1_{t}.tif"
    if dest.exists() or (out / f"{t}.missing").exists():     # .missing: no 3DEP tile there (ocean, Mexico)
        return t, "have"
    h = sess.head(url, timeout=60)
    if h.status_code != 200:
        (out / f"{t}.missing").touch()
        return t, f"none ({h.status_code})"
    download(url, dest, sess)
    return t, "ok"


with ThreadPoolExecutor(3) as ex:
    for t, st in ex.map(fetch, tiles):
        print(t, st, flush=True)
