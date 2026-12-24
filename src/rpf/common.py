"""Shared paths, grid definition and HTTP helpers for the rare plant finder."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import requests
import yaml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[2]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())

RAW = ROOT / "data" / "raw"
INTERIM = ROOT / "data" / "interim"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "outputs"
for _p in (RAW, INTERIM, PROC, OUT):
    _p.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- grid
CRS = CFG["grid"]["crs"]            # California Albers (EPSG:3310)
RES = float(CFG["grid"]["res"])     # metres
XMIN, YMIN, XMAX, YMAX = CFG["grid"]["bounds"]
NX = int(round((XMAX - XMIN) / RES))
NY = int(round((YMAX - YMIN) / RES))


def grid_transform():
    from rasterio.transform import from_origin
    return from_origin(XMIN, YMAX, RES, RES)


def grid_profile(dtype="float32", nodata=np.nan, count=1):
    return dict(driver="GTiff", width=NX, height=NY, count=count, dtype=dtype,
                crs=CRS, transform=grid_transform(), nodata=nodata,
                compress="deflate", tiled=True, blockxsize=512, blockysize=512,
                BIGTIFF="IF_SAFER")


def write_grid(path, arr, dtype="float32", nodata=np.nan):
    import rasterio
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **grid_profile(dtype, nodata)) as dst:
        dst.write(arr.astype(dtype), 1)


def read_grid(path):
    import rasterio
    with rasterio.open(path) as src:
        a = src.read(1)
        if src.nodata is not None and not (isinstance(src.nodata, float) and math.isnan(src.nodata)):
            a = np.where(a == src.nodata, np.nan, a.astype("float32")) if a.dtype.kind == "f" else a
    return a


def xy_to_rc(x, y):
    c = np.floor((np.asarray(x) - XMIN) / RES).astype(int)
    r = np.floor((YMAX - np.asarray(y)) / RES).astype(int)
    return r, c


def rc_to_xy(r, c):
    x = XMIN + (np.asarray(c) + 0.5) * RES
    y = YMAX - (np.asarray(r) + 0.5) * RES
    return x, y


_tf_cache = {}


def transformer(src="EPSG:4326", dst=None):
    from pyproj import Transformer
    dst = dst or CRS
    key = (src, dst)
    if key not in _tf_cache:
        _tf_cache[key] = Transformer.from_crs(src, dst, always_xy=True)
    return _tf_cache[key]


def lonlat_to_xy(lon, lat):
    return transformer("EPSG:4326", CRS).transform(np.asarray(lon), np.asarray(lat))


def xy_to_lonlat(x, y):
    return transformer(CRS, "EPSG:4326").transform(np.asarray(x), np.asarray(y))


# ---------------------------------------------------------------- http
UA = "rareplant-finder/0.1 (personal hobby project; python-requests)"


def session(total_retries=6, backoff=2.0):
    s = requests.Session()
    retry = Retry(total=total_retries, backoff_factor=backoff,
                  status_forcelist=(429, 500, 502, 503, 504),
                  allowed_methods=frozenset(["GET", "POST", "HEAD"]))
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=8))
    s.headers["User-Agent"] = UA
    return s


class RateLimited:
    """Wrap a session so successive calls are at least `min_interval` s apart."""

    def __init__(self, min_interval=1.0, sess=None):
        self.s = sess or session()
        self.min_interval = min_interval
        self._last = 0.0

    def get(self, url, **kw):
        wait = self.min_interval - (time.time() - self._last)
        if wait > 0:
            time.sleep(wait)
        kw.setdefault("timeout", 120)
        r = self.s.get(url, **kw)
        self._last = time.time()
        return r

    def get_json(self, url, **kw):
        for attempt in range(6):
            r = self.get(url, **kw)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(5 * (attempt + 1))
                continue
            r.raise_for_status()
        r.raise_for_status()


def download(url, dest, sess=None, chunk=1 << 20, min_size=1):
    """Stream `url` to `dest` unless it already exists. Returns Path."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size >= min_size:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    s = sess or session()
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(5):
        try:
            with s.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for b in r.iter_content(chunk):
                        f.write(b)
            tmp.rename(dest)
            return dest
        except Exception as e:  # noqa: BLE001
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))
            print(f"retry {url}: {e}")
    return dest


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))


def load_json(path):
    return json.loads(Path(path).read_text())
