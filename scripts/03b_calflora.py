"""Read Calflora observation downloads and match them to the target plants.

Calflora's download tool needs a (free) Calflora login, so the files are downloaded by hand:
calflora.org/entry/wsearch.html, Native Status = rare, "include iNaturalist records" off,
"georeferenced records only" on, Column Set = Basic Data plus Management Status, Number of Plants
and Error Radius, Output Format = CSV. Put the file(s) in data/raw/calflora/.

* iNaturalist copies are dropped (iNaturalist is downloaded directly).
* Names are matched to targets exactly, through a few synonyms (Calflora follows the Jepson
  eFlora, the targets follow iNaturalist), and infraspecific names also count for a species target.
* A record that repeats one we already have (same plant, same date, within 2 km; or same
  plant, same year and within 250 m when either date is only a year) is flagged `dup`.
* Location Quality / Error Radius become a coordinate uncertainty.

Output: data/interim/occ_calflora.parquet (same columns as the other sources plus
status, n_plants, dup).
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import INTERIM, NX, NY, PROC, RAW, lonlat_to_xy, xy_to_rc  # noqa: E402

SYN = {  # Calflora (Jepson) name -> target name (iNaturalist)
    "fritillaria lanceolata tristulis": "Fritillaria affinis tristulis",
    "dicentra formosa oregana": "Dicentra formosa oregona",
    "piperia michaelii": "Platanthera michaelii",
    "piperia candida": "Platanthera candida",
    "piperia yadonii": "Platanthera yadonii",
    "piperia leptopetala": "Platanthera leptopetala",
    "piperia cooperi": "Platanthera cooperi",
    "piperia colemanii": "Platanthera colemanii",
    "listera cordata": "Neottia cordata",
    "malaxis monophyllos brachypoda": "Malaxis brachypoda",
    "brodiaea kinkiensis": "Triteleia clementina",
    "boschniakia hookeri": "Kopsiopsis hookeri",
    "pityopus californica": "Pityopus californicus",
    "orobanche valida valida": "Aphyllon validum validum",
    "mimulus traskiae": "Diplacus traskiae",
}
QUAL_UNC = {"high": 100.0, "medium": 1000.0, "low": 5000.0}


def norm(n):
    return re.sub(r"\s+", " ", re.sub(r"\b(ssp|subsp|var|f)\.\s*", "", str(n).lower())).strip()


def strip_html(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]*>", "", s)).strip() if isinstance(s, str) else s


def read_raw():
    files = sorted((RAW / "calflora").glob("*.csv"))
    if not files:
        return None
    d = pd.concat([pd.read_csv(f, dtype=str, encoding="cp1252", encoding_errors="replace") for f in files])
    for c in d.columns:
        d[c] = d[c].map(strip_html)
    return d.drop_duplicates("ID")


def match_targets(d, taxa):
    by_norm = {norm(n): n for n in taxa.name}
    species_targets = {norm(n) for n in taxa[taxa["rank"] == "species"].name}
    rows = []
    for n, g in d.groupby(d.Taxon.map(norm)):
        hits = set()
        if n in by_norm:
            hits.add(by_norm[n])
        if n in SYN and norm(SYN[n]) in by_norm:
            hits.add(SYN[n])
        sp = " ".join(n.split()[:2])
        if sp != n and sp in species_targets:
            hits.add(by_norm[sp])
        syn_sp = SYN.get(n, "")
        if syn_sp and " ".join(norm(syn_sp).split()[:2]) in species_targets:
            hits.add(by_norm[" ".join(norm(syn_sp).split()[:2])])
        for t in hits:
            rows.append(g.assign(target=t))
    return pd.concat(rows, ignore_index=True)


def flag_duplicates(cf, occ):
    """dup = the same observation is already in our iNaturalist / GBIF records."""
    cf["dup"] = False
    cf["dup_of"] = None
    occ = occ[~occ.obscured.astype(bool)]
    for t, g in cf.groupby("target"):
        o = occ[occ.target == t]
        if o.empty:
            continue
        tree = cKDTree(o[["x", "y"]].values)
        od, oy = o.date.fillna("").str[:10].values, o.year.values
        oid = o.record_id.values
        for i, (x, y, dt, yr) in zip(g.index, g[["x", "y", "date", "year"]].itertuples(index=False)):
            for j in tree.query_ball_point([x, y], 2000):
                same_day = dt and od[j] == dt and not dt.endswith("-01-01")
                near = np.hypot(o.x.values[j] - x, o.y.values[j] - y) <= 250
                same_year = np.isfinite(oy[j]) and oy[j] == yr
                if same_day or (same_year and near and (dt.endswith("-01-01") or len(od[j]) < 10)):
                    cf.at[i, "dup"] = True
                    cf.at[i, "dup_of"] = oid[j]
                    break
    return cf


def main():
    taxa = pd.read_csv(PROC / "taxa.csv")
    taxa = taxa[taxa.selected]
    d = read_raw()
    if d is None:
        print("no Calflora downloads in data/raw/calflora/: skipping Calflora (see README)")
        for f in ("occ_calflora.parquet", "calflora_effort.parquet"):
            (INTERIM / f).unlink(missing_ok=True)
        return
    n0 = len(d)
    d = d[(d.Source.fillna("") != "iNaturalist") & ~d.ID.str.startswith("in")]
    d = d.assign(lat=pd.to_numeric(d.Latitude, errors="coerce"), lon=pd.to_numeric(d.Longitude, errors="coerce"))
    d = d.dropna(subset=["lat", "lon"])
    print(f"{n0} Calflora records, {len(d)} with coordinates and not copied from iNaturalist")
    # every rare-plant record, whatever the plant: where Calflora contributors have surveyed
    # (used as comparison points when checking the habitat models)
    er_all = pd.to_numeric(d.get("Error Radius (m)"), errors="coerce")
    good = (d["Location Quality"].str.lower().isin(["high", "medium"])) & ~(er_all > 1000)
    ex, ey = lonlat_to_xy(d.lon.values[good.values], d.lat.values[good.values])
    ok = np.isfinite(ex) & np.isfinite(ey)
    er_, ec_ = xy_to_rc(np.where(ok, ex, 0), np.where(ok, ey, 0))
    eff = pd.DataFrame(dict(taxon=d.Taxon.map(norm).values[good.values], x=ex, y=ey, row=er_, col=ec_,
                            year=pd.to_numeric(d.Date.str[:4], errors="coerce").values[good.values]))
    eff = eff[ok & (eff.row >= 0) & (eff.row < NY) & (eff.col >= 0) & (eff.col < NX)]
    eff.to_parquet(INTERIM / "calflora_effort.parquet")
    cf = match_targets(d, taxa)
    er = pd.to_numeric(cf["Error Radius (m)"], errors="coerce") if "Error Radius (m)" in cf else np.nan
    q = cf["Location Quality"].str.lower().map(QUAL_UNC).fillna(5000.0)
    unc = np.where(np.isfinite(er) & (er > 0), er, q)
    unc = np.where(cf["Location Quality"].str.lower() == "low", np.maximum(unc, 2000.0), unc)
    x, y = lonlat_to_xy(cf.lon.values, cf.lat.values)
    fin = np.isfinite(x) & np.isfinite(y)
    cf, x, y = cf[fin], x[fin], y[fin]
    r, c = xy_to_rc(x, y)
    out = pd.DataFrame(dict(
        target=cf.target, source="Calflora", record_id="calflora:" + cf.ID,
        url="https://www.calflora.org/entry/occdetail.html?seq_num=" + cf.ID,
        lat=cf.lat, lon=cf.lon, date=cf.Date, uncertainty_m=unc, obscured=False,
        quality=cf["Location Quality"], basis="HUMAN_OBSERVATION", taxon_name=cf.Taxon,
        year=pd.to_numeric(cf.Date.str[:4], errors="coerce"), institution=cf.Source,
        dataset="Calflora", catalog=cf.ID, recorded_by=cf.Observer,
        locality=cf["Location Description"], issues="",
        status=cf.get("Management Status"), n_plants=cf.get("Number of Plants"),
        x=x, y=y, row=r, col=c))
    out = out[(out.row >= 0) & (out.row < NY) & (out.col >= 0) & (out.col < NX)].reset_index(drop=True)
    occ = pd.concat([pd.read_parquet(INTERIM / "occ_inat.parquet"), pd.read_parquet(INTERIM / "occ_gbif.parquet")],
                    ignore_index=True).dropna(subset=["lat", "lon"])
    occ["year"] = pd.to_numeric(occ.get("year"), errors="coerce").fillna(pd.to_datetime(occ.date, errors="coerce").dt.year)
    occ["date"] = occ.date.astype(str).replace({"None": None, "nan": None})
    occ["x"], occ["y"] = lonlat_to_xy(occ.lon.values, occ.lat.values)
    out = flag_duplicates(out, occ)
    out.to_parquet(INTERIM / "occ_calflora.parquet")
    print(f"{len(out)} records of {out.target.nunique()} target plants; {int(out.dup.sum())} already in our data")
    print(out.groupby("target").agg(n=("dup", "size"), new=("dup", lambda s: int((~s).sum())))
          .sort_values("new", ascending=False).head(25).to_string())


if __name__ == "__main__":
    main()
