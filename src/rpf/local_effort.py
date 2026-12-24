"""How many plant observations people have posted near a grid cell, by month.

GBIF "human observation" records of plants since 2008 (almost all iNaturalist) within the known radius
(1.5 km) of the cell centre, one query per cell with a month facet. Results are cached line by line in
data/raw/local_effort/cache.jsonl, so interrupted runs resume, and shipped as data/interim/local_effort.csv.
"""
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .common import CFG, INTERIM, RAW, rc_to_xy, session, xy_to_lonlat

RADIUS_KM = CFG["novelty"]["known_radius_m"] / 1000
SINCE = 2008
MCOLS = [f"m{m:02d}" for m in range(1, 13)]
CACHE = RAW / "local_effort" / "cache.jsonl"
CSV = INTERIM / "local_effort.csv"
_lock = threading.Lock()
_sess = None


def load():
    """{(row, col): row dict} from the shipped CSV plus anything in the download cache."""
    out = {}
    if CSV.exists():
        for o in pd.read_csv(CSV).to_dict("records"):
            out[(int(o["row"]), int(o["col"]))] = o
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            o = json.loads(line)
            out[(o["row"], o["col"])] = o
    return out


def save(done):
    pd.DataFrame(list(done.values())).drop_duplicates(["row", "col"]).to_csv(CSV, index=False)


def _query(rc):
    global _sess
    if _sess is None:
        _sess = session()
    r, c = rc
    x, y = rc_to_xy(r, c)
    lon, lat = xy_to_lonlat(x, y)
    params = dict(taxonKey=6, geoDistance=f"{lat:.5f},{lon:.5f},{RADIUS_KM}km", year=f"{SINCE},2030",
                  basisOfRecord="HUMAN_OBSERVATION", occurrenceStatus="PRESENT", hasGeospatialIssue="false",
                  limit=0, facet="month", facetLimit=12)
    for attempt in range(8):
        try:
            resp = _sess.get("https://api.gbif.org/v1/occurrence/search", params=params, timeout=60)
            if resp.status_code == 429 or resp.status_code >= 500:
                time.sleep(2 ** attempt)
                continue
            resp.raise_for_status()
            d = resp.json()
            months = {int(f["name"]): f["count"] for fc in d.get("facets", []) for f in fc["counts"]}
            out = dict(row=int(r), col=int(c), total=int(d["count"]), **{f"m{m:02d}": int(months.get(m, 0)) for m in range(1, 13)})
            with _lock, open(CACHE, "a") as fh:
                fh.write(json.dumps(out) + "\n")
            return out
        except Exception as e:  # noqa: BLE001
            if attempt == 7:
                print("failed", rc, e, flush=True)
            time.sleep(2 ** attempt)
    return None


def fetch(cells, done=None, threads=6):
    """Make sure every (row, col) in `cells` is in `done` (querying GBIF for the missing ones)."""
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = load() if done is None else done
    todo = sorted({(int(r), int(c)) for r, c in cells} - set(done))
    print(f"local effort: {len(todo)} of {len(set(cells))} cells to query", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(threads) as ex:
        for i, o in enumerate(ex.map(_query, todo)):
            if o:
                done[(o["row"], o["col"])] = o
            if i and i % 500 == 0:
                print(f"  {i}/{len(todo)} {time.time() - t0:.0f}s", flush=True)
    if todo or not CSV.exists():
        save(done)
    return done


def monthly(done):
    return {k: np.array([v[m] for m in MCOLS], float) for k, v in done.items()}
