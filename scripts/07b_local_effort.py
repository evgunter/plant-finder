"""How hard people have looked around each old record: the number of plant observations (GBIF
"human observation" records since 2008, which are almost all iNaturalist) within the known radius
(1.5 km) of each old-record site, split by month so the flowering window can be picked later.

Used by 11_candidates.py to judge whether an old record is still worth looking for: a place where
thousands of plants have been photographed in the flowering season without anyone posting this one
probably lost it (or never really had it). 11_candidates.py fetches the same numbers for candidate
new-habitat sites itself (src/rpf/local_effort.py).

Output: data/interim/local_effort.csv  (row, col, total, m01..m12)
Cache:  data/raw/local_effort/cache.jsonl (one line per finished query, so re-runs resume)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, PROC, xy_to_rc  # noqa: E402
from rpf.local_effort import fetch  # noqa: E402

OLD = CFG["novelty"]["rediscovery_last_seen_before"]


def old_group_cells():
    """Cells of every old-record group, grouped exactly as 11_candidates.py does."""
    occ = pd.read_parquet(PROC / "occurrences.parquet")
    p = occ[occ.precise]
    old = p[(p.year < OLD) & (p.uncertainty_m.isna() | (p.uncertainty_m <= 2000))]
    g = old.groupby(["target", old.row // 6, old.col // 6]).agg(x=("x", "mean"), y=("y", "mean"))
    r, c = xy_to_rc(g.x.values, g.y.values)
    return list(zip(r.tolist(), c.tolist()))


if __name__ == "__main__":
    done = fetch(old_group_cells())
    print("cells with data:", len(done), "; median plant observations within 1.5 km:",
          float(np.median([v["total"] for v in done.values()])))
