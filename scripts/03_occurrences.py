"""Download occurrence records for the selected taxa.

* iNaturalist (API v2): every verifiable observation in the study bbox, including
  "needs ID" ones (GBIF only has research grade, CC-licensed ones). Obscured records are kept
  but flagged: their public coordinates are random within a ~0.2 deg cell.
* GBIF: every non-iNaturalist record (herbarium specimens from CCH member herbaria, agency
  surveys, other observation platforms).

Outputs data/interim/occ_inat.parquet, occ_gbif.parquet and occurrences.parquet (combined,
harmonised).
"""
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, INTERIM, PROC, RAW, RateLimited, load_json, save_json, session  # noqa: E402

W, S, E, N = CFG["bbox_lonlat"]
INAT_DATASET = "50c9509d-22c7-4a22-a47d-8c48425ef4a7"
taxa = pd.read_csv(PROC / "taxa.csv")
taxa = taxa[taxa.selected]
cache_dir = RAW / "occ"
cache_dir.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ iNaturalist
inat = RateLimited(1.05)
FIELDS = ("id,observed_on,location,obscured,positional_accuracy,public_positional_accuracy,"
          "geoprivacy,taxon_geoprivacy,quality_grade,taxon.id,taxon.name,taxon.rank")


def inat_taxon(tid):
    f = cache_dir / f"inat_{tid}.json"
    if f.exists():
        return load_json(f)
    rows, id_above = [], 0
    while True:
        d = inat.get_json("https://api.inaturalist.org/v2/observations", params=dict(
            taxon_id=tid, verifiable="true", swlat=S, swlng=W, nelat=N, nelng=E, per_page=200,
            order_by="id", order="asc", id_above=id_above, fields=FIELDS))
        res = d["results"]
        rows += res
        if len(res) < 200:
            break
        id_above = res[-1]["id"]
    save_json(rows, f)
    return rows


def run_inat():
    out = []
    for i, r in enumerate(taxa.itertuples()):
        rows = inat_taxon(int(r.inat_id))
        for o in rows:
            if not o.get("location"):
                continue
            lat, lon = map(float, o["location"].split(","))
            out.append(dict(target=r.name, source="iNaturalist", record_id=f"inat:{o['id']}",
                            url=f"https://www.inaturalist.org/observations/{o['id']}",
                            lat=lat, lon=lon, date=o.get("observed_on"),
                            uncertainty_m=(o.get("public_positional_accuracy") if o.get("obscured")
                                           else o.get("positional_accuracy")),
                            obscured=bool(o.get("obscured")), quality=o.get("quality_grade"),
                            basis="HUMAN_OBSERVATION", taxon_name=(o.get("taxon") or {}).get("name")))
        print(f"inat {i + 1}/{len(taxa)} {r.name}: {len(rows)}", flush=True)
    df = pd.DataFrame(out)
    df.to_parquet(INTERIM / "occ_inat.parquet")
    return df


# ------------------------------------------------------------------ GBIF
gb = session(total_retries=2, backoff=5)
GBIF = "https://api.gbif.org/v1"


def gbif_get(url, params):
    """GET with polite pacing and long back-off on HTTP 429."""
    for attempt in range(10):
        time.sleep(0.4)
        try:
            r = gb.get(url, params=params, timeout=120)
        except Exception as e:  # noqa: BLE001  (urllib3 raises after its own retries)
            print("gbif retry", attempt, e, flush=True)
            time.sleep(30 * (attempt + 1))
            continue
        if r.status_code == 200:
            return r.json()
        time.sleep(30 * (attempt + 1))
    r.raise_for_status()


def gbif_name(r):
    parts = r["name"].split()
    if r["rank"] == "variety" and len(parts) == 3:
        return f"{parts[0]} {parts[1]} var. {parts[2]}"
    if r["rank"] == "subspecies" and len(parts) == 3:
        return f"{parts[0]} {parts[1]} subsp. {parts[2]}"
    return r["name"]


def gbif_key(name):
    d = gb.get(f"{GBIF}/species/match", params=dict(name=name, kingdom="Plantae"), timeout=60).json()
    if d.get("matchType") in ("EXACT", "FUZZY") and d.get("confidence", 0) >= 90:
        return d.get("acceptedUsageKey") or d.get("usageKey")
    return None


KEEP = ["key", "datasetKey", "basisOfRecord", "institutionCode", "collectionCode", "catalogNumber",
        "decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters", "eventDate", "year",
        "month", "scientificName", "acceptedScientificName", "taxonRank", "recordedBy", "locality",
        "informationWithheld", "occurrenceID", "references", "stateProvince", "county", "issues",
        "establishmentMeans", "occurrenceStatus"]


def gbif_taxon(row):
    name = gbif_name(row)
    f = cache_dir / f"gbif_{int(row.inat_id)}.json"
    if f.exists():
        return name, load_json(f)
    key = gbif_key(name)
    if key is None:
        save_json([], f)
        return name, []
    base = dict(taxonKey=key, decimalLatitude=f"{S},{N}", decimalLongitude=f"{W},{E}",
                hasCoordinate="true", hasGeospatialIssue="false", occurrenceStatus="PRESENT")
    fac = gbif_get(f"{GBIF}/occurrence/search", params=dict(base, limit=0, facet="datasetKey", facetLimit=500))
    dsets = [c["name"] for c in (fac.get("facets") or [{}])[0].get("counts", []) if c["name"] != INAT_DATASET]
    rows = []
    for ds in dsets:
        off = 0
        while True:
            d = gbif_get(f"{GBIF}/occurrence/search", params=dict(base, datasetKey=ds, limit=300, offset=off))
            for o in d["results"]:
                rows.append({k: o.get(k) for k in KEEP})
            off += 300
            if d.get("endOfRecords", True) or off >= 99_000:
                break
    save_json(rows, f)
    return name, rows


def run_gbif(cached_only=False):
    """cached_only: assemble from already-downloaded taxa only (lets model fitting start early)."""
    out = []
    recs = list(taxa.iterrows())
    if cached_only:
        recs = [(i, r) for i, r in recs if (cache_dir / f"gbif_{int(r.inat_id)}.json").exists()]
    with ThreadPoolExecutor(1) as ex:
        for (_, r), (name, rows) in zip(recs, ex.map(lambda ir: gbif_taxon(ir[1]), recs)):
            for o in rows:
                out.append(dict(target=r["name"], source="GBIF", record_id=f"gbif:{o['key']}",
                                url=f"https://www.gbif.org/occurrence/{o['key']}",
                                lat=o["decimalLatitude"], lon=o["decimalLongitude"],
                                date=(o.get("eventDate") or "")[:10] or (str(o["year"]) if o.get("year") else None),
                                year=o.get("year"), uncertainty_m=o.get("coordinateUncertaintyInMeters"),
                                obscured=bool(o.get("informationWithheld")) and "oordinate" in (o.get("informationWithheld") or ""),
                                quality=None, basis=o.get("basisOfRecord"),
                                institution=o.get("institutionCode"), dataset=o.get("datasetKey"),
                                catalog=o.get("catalogNumber"), recorded_by=o.get("recordedBy"),
                                locality=o.get("locality"), taxon_name=o.get("scientificName"),
                                issues=",".join(o.get("issues") or [])))
            print(f"gbif {r['name']} ({name}): {len(rows)}", flush=True)
    df = pd.DataFrame(out)
    df.to_parquet(INTERIM / "occ_gbif.parquet")
    return df


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    t0 = time.time()
    if which in ("gbif", "both"):
        run_gbif()
    if which == "gbif_cached":
        run_gbif(cached_only=True)
    if which in ("inat", "both"):
        run_inat()
    print(f"done in {time.time() - t0:.0f}s")
