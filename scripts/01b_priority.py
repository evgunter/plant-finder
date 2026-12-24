"""Score taxa: priority = coolness x rarity, and choose which to download/model.

rarity weight:  CNPS 1A/1B/2A/2B -> 1.0, rank 3 -> 0.8, rank 4 -> 0.7,
                unranked -> by number of iNat records in the study bbox.
priority     = (coolness/5)^1.5 * rarity   (favourites get a 1.5x boost)
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import PROC, ROOT  # noqa: E402

df = pd.read_csv(PROC / "taxa_inat.csv")


def crpr(s):
    if not isinstance(s, str):
        return None
    m = re.match(r"\s*([1-4][AB]?)(\.\d)?", s)
    return (m.group(1) + (m.group(2) or "")) if m else None


df["crpr"] = df.cnps_rank.map(crpr)
base = df.crpr.str.extract(r"^([1-4][AB]?)")[0]


def rarity(row, b):
    if isinstance(b, str):
        if b in ("1A", "1B", "2A", "2B"):
            return 1.0
        return {"3": 0.8, "4": 0.7}.get(b, 0.7)
    n = row.inat_obs_bbox if pd.notna(row.inat_obs_bbox) else 0
    if n < 200:
        return 0.6
    if n < 1000:
        return 0.45
    if n < 3000:
        return 0.3
    return 0.15


df["rarity"] = [rarity(r, b) for (_, r), b in zip(df.iterrows(), base)]
# your edits: data/taxa_overrides.csv with columns name, coolness, favourite (1/0), include (1 = always, 0 = never)
ov = pd.read_csv(ROOT / "data" / "taxa_overrides.csv") if (ROOT / "data" / "taxa_overrides.csv").exists() else None
if ov is not None and "favourite" in ov:
    fav = ov.dropna(subset=["favourite"]).set_index("name")["favourite"].astype(bool)
    df["favourite"] = [bool(fav.get(n, f)) for n, f in zip(df.name, df.favourite)]
df["priority"] = (df.coolness / 5.0) ** 1.5 * df.rarity * df.favourite.map({True: 1.5, False: 1.0})
df["selected"] = df.priority >= 0.25
if ov is not None and "include" in ov:
    inc = ov.dropna(subset=["include"]).set_index("name")["include"].astype(int)
    df["selected"] = [bool(inc[n]) if n in inc.index else s for n, s in zip(df.name, df.selected)]
df = df.sort_values("priority", ascending=False).reset_index(drop=True)
df.to_csv(PROC / "taxa.csv", index=False)
sel = df[df.selected]
print(f"{len(sel)} of {len(df)} taxa selected; iNat records to fetch ~{sel.inat_obs_bbox.fillna(0).sum():,.0f}")
print(sel.groupby("clade").size().sort_values(ascending=False).to_string())
