"""Build the list of target taxa.

For each clade in CLADES we ask iNaturalist which native species / infraspecific taxa have
been observed inside the study bbox (and GBIF for herbarium-only taxa), then attach CNPS
California Rare Plant Ranks (iNat carries them) and a 'coolness' score.

Output: data/processed/taxa.csv  (edit the `coolness` column to taste and re-run later steps;
        rows you edit are preserved in data/taxa_overrides.csv)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, PROC, RAW, ROOT, RateLimited, load_json, save_json  # noqa: E402

INAT = "https://api.inaturalist.org/v1"
W, S, E, N = CFG["bbox_lonlat"]
BOX = dict(swlat=S, swlng=W, nelat=N, nelng=E)

# clade -> default coolness (0-5).  Species overrides below.
CLADES = {
    # the lilies asked for
    "Calochortus": 5, "Fritillaria": 5, "Erythronium": 5, "Lilium": 5,
    # orchids, peonies, bleeding hearts, named favourites
    "Orchidaceae": 4, "Paeonia": 4, "Dicentra": 4, "Ehrendorferia": 3,
    "Diplacus": 2, "Triantha": 4,
    # odd and striking things suggested by Claude (edit freely)
    "Darlingtonia": 5, "Pinguicula": 5, "Drosera": 3,
    "Monotropoideae": 4,            # snow plant, sugar stick, gnome plant, ghost pipe ...
    "Scoliopus": 4, "Trillium": 4, "Clintonia": 4, "Lewisia": 4,
    "Aristolochia": 3, "Kopsiopsis": 3, "Aphyllon": 2, "Pholisma": 4,
    "Carpenteria": 4, "Romneya": 3, "Delphinium": 2, "Aquilegia": 2,
    "Brodiaeoideae": 2,             # Brodiaea, Triteleia, Dichelostemma, Bloomeria ...
    "Clarkia": 1, "Streptanthus": 2, "Fremontodendron": 2, "Cypripedium": 5,
}
OVERRIDES = {
    # user favourites / explicit asks
    "Calochortus raichei": 5, "Fritillaria pluriflora": 5, "Fritillaria falcata": 5,
    "Diplacus pictus": 5, "Triantha occidentalis": 5, "Paeonia brownii": 5,
    # orchids that are especially striking
    "Cephalanthera austiniae": 5, "Calypso bulbosa": 5, "Corallorhiza striata": 4,
    "Cypripedium montanum": 5, "Cypripedium californicum": 5, "Cypripedium fasciculatum": 4,
    "Epipactis helleborine": 0,     # invasive
    # bleeding hearts
    "Dicentra uniflora": 5, "Dicentra pauciflora": 4, "Dicentra nevadensis": 4, "Dicentra formosa": 3,
    # others
    "Lewisia disepala": 5, "Lewisia cotyledon": 4, "Lewisia kelloggii": 4, "Lewisia cantelovii": 4,
    "Pityopus californicus": 5, "Allotropa virgata": 4, "Sarcodes sanguinea": 4,
    "Monotropa uniflora": 4, "Hemitomes congestum": 4, "Pleuricospora fimbriolata": 4,
    "Delphinium luteum": 4, "Delphinium bakeri": 3, "Clarkia breweri": 3, "Clarkia franciscana": 3,
    "Aquilegia eximia": 3, "Streptanthus polygaloides": 3, "Streptanthus glandulosus": 3,
    "Diplacus mohavensis": 4,
}
FAVOURITES = {"Calochortus raichei", "Fritillaria pluriflora", "Fritillaria falcata"}
# single plants outside the clades above: name -> (group label, coolness)
SINGLE = {
    "Dudleya densiflora": ("Dudleya", 5),     # San Gabriel Mountains dudleya, asked for by name
}

api = RateLimited(1.1)


def taxon_id(name):
    cache = RAW / "inat_taxa" / "taxon_ids.json"
    ids = load_json(cache) if cache.exists() else {}
    if name not in ids:
        d = api.get_json(f"{INAT}/taxa", params=dict(q=name, per_page=10))
        hit = [t for t in d["results"] if t["name"].lower() == name.lower()]
        if not hit:
            raise SystemExit(f"no iNat taxon for {name}")
        ids[name] = [hit[0]["id"], hit[0]["rank"]]
        save_json(ids, cache)
    return tuple(ids[name])


def species_counts(tid):
    cache = RAW / "inat_taxa" / f"species_counts_{tid}.json"
    if cache.exists():
        return load_json(cache)
    rows = _species_counts(tid)
    save_json(rows, cache)
    return rows


def _species_counts(tid):
    rows, page = [], 1
    while True:
        d = api.get_json(f"{INAT}/observations/species_counts",
                         params=dict(taxon_id=tid, verifiable="true", per_page=500, page=page, **BOX))
        rows += d["results"]
        if page * 500 >= d["total_results"]:
            return rows
        page += 1


def descendants(tid):
    cache = RAW / "inat_taxa" / f"descendants_{tid}.json"
    if cache.exists():
        return load_json(cache)
    rows, page = [], 1
    while True:
        d = api.get_json(f"{INAT}/taxa", params=dict(taxon_id=tid, rank="species,subspecies,variety",
                                                      is_active="true", per_page=200, page=page))
        rows += [dict(id=t["id"], name=t["name"], rank=t["rank"],
                      preferred_common_name=t.get("preferred_common_name", "")) for t in d["results"]]
        if page * 200 >= d["total_results"] or page >= 10:
            break
        page += 1
    save_json(rows, cache)
    return rows


def taxa_details(ids):
    ids = list(ids)
    cache = RAW / "inat_taxa" / "details.json"
    have = {int(k): v for k, v in load_json(cache).items()} if cache.exists() else {}
    need = [i for i in ids if i not in have]
    if need:
        have.update(_taxa_details(need))
        save_json({str(k): v for k, v in have.items()}, cache)
    return {i: have[i] for i in ids if i in have}


def _taxa_details(ids):
    out = {}
    ids = list(ids)
    for i in range(0, len(ids), 30):
        d = api.get_json(f"{INAT}/taxa/{','.join(map(str, ids[i:i + 30]))}", params=dict(preferred_place_id=14))
        for t in d["results"]:
            out[t["id"]] = t
    return out


rows = []
for clade, cool in CLADES.items():
    tid, rank = taxon_id(clade)
    sc = species_counts(tid)
    print(f"{clade:18s} id={tid:<8d} {len(sc)} leaf taxa in bbox", flush=True)
    for r in sc:
        t = r["taxon"]
        if t["rank"] not in ("species", "subspecies", "variety", "form"):
            continue
        rows.append(dict(inat_id=t["id"], name=t["name"], rank=t["rank"], clade=clade,
                         clade_coolness=cool, common=t.get("preferred_common_name", ""),
                         inat_obs_bbox=r["count"]))
    # Rare varieties/subspecies (and rare species with no iNat records in the bbox) are found by
    # listing every descendant taxon of the clade and keeping those with a CNPS rank.
    if clade in ("Orchidaceae",):
        continue
    for t in descendants(tid):
        rows.append(dict(inat_id=t["id"], name=t["name"], rank=t["rank"], clade=clade,
                         clade_coolness=cool, common=t.get("preferred_common_name", ""),
                         inat_obs_bbox=None, _desc_only=True))
for name, (clade, cool) in SINGLE.items():
    tid, rank = taxon_id(name)
    n = sum(r["count"] for r in species_counts(tid) if r["taxon"]["id"] == tid) or None
    rows.append(dict(inat_id=tid, name=name, rank=rank, clade=clade, clade_coolness=cool,
                     common="", inat_obs_bbox=n))
    print(f"{name:18s} id={tid:<8d} {n} records in bbox", flush=True)
df = pd.DataFrame(rows)
df = df.sort_values("inat_obs_bbox", na_position="last").drop_duplicates("inat_id")

# details: conservation status, establishment, photo, parent species
det = taxa_details(df.inat_id)
has_cnps = {tid for tid, t in det.items()
            if any((c.get("authority") or "").upper() == "CNPS" for c in t.get("conservation_statuses", []))}
# keep descendant-only rows only if CNPS ranked
df = df[(df.get("_desc_only") != True) | df.inat_id.isin(has_cnps)].drop(columns="_desc_only")  # noqa: E712
cnps, natserve, photo, attribution, native_ca, ancestry_species, geopriv = {}, {}, {}, {}, {}, {}, {}
for tid, t in det.items():
    for c in t.get("conservation_statuses", []):
        a = (c.get("authority") or "").upper()
        if a == "CNPS":
            cnps[tid] = c.get("status")
        if a == "NATURESERVE" and (c.get("place") or {}).get("name") == "California":
            natserve[tid] = c.get("status")
        if c.get("geoprivacy") in ("obscured", "private"):
            geopriv[tid] = c.get("geoprivacy")
    ph = t.get("default_photo") or {}
    photo[tid] = ph.get("medium_url") or ph.get("square_url")
    attribution[tid] = ph.get("attribution")
    em = t.get("establishment_means") or {}
    native_ca[tid] = em.get("establishment_means") if em else None
    ancestry_species[tid] = None
    if t["rank"] != "species":
        for a in t.get("ancestors", []):
            if a["rank"] == "species":
                ancestry_species[tid] = a["name"]
df["cnps_rank"] = df.inat_id.map(cnps)
df["natureserve_ca"] = df.inat_id.map(natserve)
df["inat_geoprivacy"] = df.inat_id.map(geopriv)
df["photo_url"] = df.inat_id.map(photo)
df["photo_attribution"] = df.inat_id.map(attribution)
df["species"] = [ancestry_species.get(i) or n for i, n in zip(df.inat_id, df.name)]
df["establishment"] = df.inat_id.map(native_ca)
blank = df.common.isna() | (df.common == "")
df.loc[blank, "common"] = df.loc[blank, "inat_id"].map(lambda i: det.get(i, {}).get("preferred_common_name", ""))


def cool(row):
    for key in (row["name"], row["species"]):
        if key in OVERRIDES:
            return OVERRIDES[key]
    return row["clade_coolness"]


df["coolness"] = df.apply(cool, axis=1)
df["favourite"] = df.name.isin(FAVOURITES) | df.species.isin(FAVOURITES)

# drop introduced taxa (iNat establishment means for California)
intro = df.establishment.isin(["introduced", "invasive"])
print("dropping introduced:", list(df.loc[intro, "name"]))
df = df[~intro & (df.coolness > 0)]

user_edits = ROOT / "data" / "taxa_overrides.csv"
if user_edits.exists():
    ov = pd.read_csv(user_edits).dropna(subset=["coolness"]).set_index("name")["coolness"]
    df["coolness"] = [ov.get(n, c) for n, c in zip(df.name, df.coolness)]

df = df.sort_values(["clade", "name"]).reset_index(drop=True)
df.to_csv(PROC / "taxa_inat.csv", index=False)
print(df.groupby("clade").size())
print("CNPS-ranked:", df.cnps_rank.notna().sum(), "of", len(df))
