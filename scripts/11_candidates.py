"""Turn habitat models into a ranked list of places to look.

For each modelled taxon:
  * candidate patches: suitable habitat (>= 10th-percentile training-presence threshold) more than
    `novelty.known_radius_m` from any known record of the taxon, reachable within the drive /
    hike limits. Spots are picked by the chance the plant grows there (11a_presence_model.py,
    src/rpf/presence.py) times ease of access, then scored by that chance once the search effort
    around each spot is known.
  * rediscoveries: old records (before `rediscovery_last_seen_before`) with nothing recorded
    within the known radius since `rediscovery_recent_since`, scored by the chance the population
    is still there (see "is an old population still there?" below).
  * known populations: recent precise records, clustered at ~3 km, with access info.
Every site gets: drive time from Oakland to the nearest car-accessible road, miles of dirt road,
hike effort, off-trail distance and terrain, land manager / named park, survey intensity and a
predicted bloom window.

Outputs: data/processed/sites.parquet, outputs/sites.csv
"""
import json
import re
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, INTERIM, NX, NY, OUT, PROC, RES, read_grid, rc_to_xy, xy_to_lonlat  # noqa: E402

A = INTERIM / "access"
KNOWN_R = CFG["novelty"]["known_radius_m"]
MAX_DRIVE = CFG["drive"]["max_hours"]
IDEAL_DRIVE = CFG["drive"]["ideal_hours"]
MAX_HIKE = CFG["hike"]["max_trail_miles_one_way"]
OLD = CFG["novelty"]["rediscovery_last_seen_before"]
RECENT = CFG["novelty"]["rediscovery_recent_since"]
# New-habitat spots are picked separately at several distances from known records, so the map can trade chance
# (highest close to known populations) against novelty: per band, CAND_PER_BAND candidates by chance x access, of
# which the best KEEP_PER_BAND survive the search-effort check.
BANDS_KM = [1.5, 3, 6, 12]
KEEP_PER_BAND = [6, 4, 4, 4]
CAND_PER_BAND = [3 * k for k in KEEP_PER_BAND]
NEW_SITE_DETECT = 0.5    # new populations are probably smaller than old known ones: half the fitted spotting rate
ISO_KM = 50              # a record with nothing else of its plant within this distance counts as isolated
ISO_MIN_RECORDS = 20     # ...but only for plants with at least this many records
DECAY = 0.85             # each further site of the same plant and kind counts this much less in the ranking

print("loading layers", flush=True)
L = {
    "drive": read_grid(A / "drive_hours.tif"),
    "hike": read_grid(A / "hike_effort_mi.tif"),
    "offtrail": read_grid(A / "offtrail_m.tif"),
    "dirt": read_grid(A / "dirt_miles.tif"),
    "effort": np.nan_to_num(read_grid(INTERIM / "effort_records_per_km2.tif"), nan=0),
    "slope": read_grid(INTERIM / "env" / "slope.tif"),
    "elev": read_grid(INTERIM / "env" / "elev.tif"),
    "conv": np.clip(np.nan_to_num(read_grid(INTERIM / "env" / "veg_ag.tif"), nan=0) +
                    np.nan_to_num(read_grid(INTERIM / "env" / "veg_dev.tif"), nan=0) +
                    np.nan_to_num(read_grid(INTERIM / "env" / "veg_water.tif"), nan=0), 0, 1),
}
with rasterio.open(INTERIM / "veg" / "dominant.tif") as s:
    L["veg"] = s.read(1)
with rasterio.open(INTERIM / "land_agency.tif") as s:
    L["agency"] = s.read(1)
TH = np.load(A / "trailhead_index.npy")
spring = np.nanmean(np.stack([read_grid(INTERIM / "phen" / f"tmean_{m:02d}.tif") for m in (2, 3, 4, 5)]), 0)
VEG = ["forest", "open woodland", "chaparral / dense brush", "open scrub (sage, desert)", "grassland / meadow",
       "rock / sparse", "riparian / wet", "farmland", "developed", "water", "dense exotic trees/shrubs"]
VEG_EASE = ["moderate", "easy", "very hard (brush)", "easy-moderate", "easy", "moderate (rocky)",
            "hard (wet, brushy)", "fenced farmland", "easy", "-", "hard"]
AGENCY = {1: ("Private / unknown", "permission needed", 0.5), 2: ("BLM", "open to the public", 1.0),
          3: ("National Forest", "open to the public", 1.0), 4: ("National Park Service", "public; park rules", 0.85),
          5: ("Fish & Wildlife Service", "often restricted", 0.6), 6: ("State land", "public; rules vary", 0.85),
          7: ("Local government", "public; rules vary", 0.85), 8: ("Tribal land", "permission needed", 0.4),
          9: ("Military", "closed", 0.02), 10: ("Bureau of Reclamation", "public; rules vary", 0.8),
          11: ("Other federal", "rules vary", 0.6)}

LANDF = np.vectorize(lambda a: AGENCY.get(int(a), AGENCY[1])[2], otypes=[np.float32])(np.arange(256))[L["agency"]]
with rasterio.open(INTERIM / "geo_class.tif") as s:
    L["geo"] = s.read(1)
L["north"] = read_grid(INTERIM / "env" / "northness.tif")
L["east"] = read_grid(INTERIM / "env" / "eastness.tif")
GEO = {1: "serpentine / ultramafic", 2: "volcanic", 3: "granitic", 4: "sedimentary", 5: "limestone / carbonate",
       6: "alluvium", 7: "metamorphic", 8: "Franciscan melange"}


def aspect_label(r, c):
    n, e = float(L["north"][r, c]), float(L["east"][r, c])
    if not (np.isfinite(n) and np.isfinite(e)) or float(L["slope"][r, c]) < 5:
        return "flat"
    a = (np.degrees(np.arctan2(e, n)) + 360) % 360
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][int(((a + 22.5) % 360) // 45)] + "-facing"


def search_area(cand, rr, cc, r0, c0, rad=8):
    """Suitable cells within ~2 km of the site as a simplified lon/lat polygon (GeoJSON string)."""
    from rasterio.features import shapes
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as stransform, unary_union
    from affine import Affine
    from rpf.common import grid_transform
    a0, a1 = max(0, rr - rad), min(cand.shape[0], rr + rad + 1)
    b0, b1 = max(0, cc - rad), min(cand.shape[1], cc + rad + 1)
    sub = cand[a0:a1, b0:b1].copy()
    yy, xx = np.ogrid[a0 - rr:a1 - rr, b0 - cc:b1 - cc]
    sub &= (yy ** 2 + xx ** 2) <= rad ** 2
    if not sub.any():
        return None
    tf = grid_transform() * Affine.translation(b0 + c0, a0 + r0)
    polys = [shape(g) for g, v in shapes(sub.astype(np.uint8), mask=sub, transform=tf) if v == 1]
    geom = unary_union(polys).simplify(60)
    geom = stransform(lambda x, y: xy_to_lonlat(x, y), geom)
    gj = mapping(geom)

    def rnd(o):
        if isinstance(o, (list, tuple)):
            return [rnd(v) for v in o]
        return round(o, 5)
    gj["coordinates"] = rnd(gj["coordinates"])
    return json.dumps(gj, separators=(",", ":"))


prot = gpd.read_parquet(INTERIM / "protected.parquet")
prot = prot[prot.name.notna() & ~prot["class"].isin(["pitch", "stadium", "marina", "resort", "track", "dog_park"])]
prot = prot.sort_values("area_km2")   # smallest (most specific) first
prot_sindex = prot.sindex


def park_name(x, y):
    from shapely.geometry import Point
    pt = Point(x, y)
    for i in prot_sindex.query(pt, predicate="intersects"):
        return prot.iloc[i]["name"]
    return None


def site_info(r, c):
    i = r * NX + c
    x, y = rc_to_xy(r, c)
    lon, lat = xy_to_lonlat(x, y)
    th = TH[i]
    thr, thc = divmod(int(th), NX)
    tx, ty = rc_to_xy(thr, thc)
    tlon, tlat = xy_to_lonlat(tx, ty)
    ag = AGENCY.get(int(L["agency"][r, c]), AGENCY[1])
    v = int(L["veg"][r, c])
    slope = float(L["slope"][r, c])
    off = float(L["offtrail"][r, c])
    terrain = (VEG[v - 1] if 1 <= v <= len(VEG) else "unknown") + \
        (", steep" if slope > 25 else ", moderate slopes" if slope > 12 else ", gentle")
    ease = VEG_EASE[v - 1] if 1 <= v <= len(VEG) else "unknown"
    if slope > 30:
        ease = "hard (steep)" if ease in ("easy", "moderate", "easy-moderate") else ease
    return dict(lon=float(lon), lat=float(lat), trailhead_lon=float(tlon), trailhead_lat=float(tlat),
                drive_h=float(L["drive"][r, c]), dirt_mi=float(L["dirt"][r, c]), hike_mi=float(L["hike"][r, c]),
                offtrail_m=off, terrain=terrain, offtrail_ease=ease if off > 150 else "on/near trail or road",
                elev_m=float(L["elev"][r, c]), land=ag[0], access_note=ag[1], land_factor=ag[2],
                park=park_name(x, y), survey_records_km2=float(L["effort"][r, c]), spring_temp=float(spring[r, c]),
                geology=GEO.get(int(L["geo"][r, c]), "unmapped"), aspect=aspect_label(r, c), slope_deg=slope)


def access_factor(info):
    d, h = info["drive_h"], info["hike_mi"]
    if not np.isfinite(d) or not np.isfinite(h) or d > MAX_DRIVE or h > MAX_HIKE:
        return 0.0
    df = 1.0 if d <= IDEAL_DRIVE else 1.0 - 0.5 * (d - IDEAL_DRIVE) / (MAX_DRIVE - IDEAL_DRIVE)
    hf = 1.0 / (1.0 + h / 3.0)
    return df * hf * info["land_factor"]


# ------------------------------------------------------------------ phenology
occ = pd.read_parquet(PROC / "occurrences.parquet")
occ["dt"] = pd.to_datetime(occ.date, errors="coerce")
occ["doy"] = occ.dt.dt.dayofyear
taxa = pd.read_csv(PROC / "taxa.csv")
taxa = taxa[taxa.selected].set_index("name")
models = pd.read_csv(PROC / "models.csv").set_index("name")


def fit_phen(rec):
    r = rec[rec.precise & rec.doy.between(1, 330) & (rec.source == "iNaturalist")]
    if len(r) < 8:
        r = rec[rec.precise & rec.doy.between(1, 330)]
    if len(r) < 5:
        return None
    t = spring[r.row.values, r.col.values]
    ok = np.isfinite(t)
    t, d = t[ok], r.doy.values[ok].astype(float)
    if len(d) < 5:
        return None
    lo, hi = np.percentile(d, [5, 95])
    keep = (d >= lo) & (d <= hi)
    t, d = t[keep], d[keep]
    if len(d) >= 15 and np.ptp(t) > 2:
        b, a = np.polyfit(t, d, 1)
        b = float(np.clip(b, -15, 2))
        a = float(np.median(d - b * t))
    else:
        b, a = -5.0, float(np.median(d + 5.0 * t))
    sd = float(np.std(d - (a + b * t)))
    return a, b, max(8.0, min(sd, 30.0))


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def doy_label(d):
    d = int(np.clip(d, 1, 365))
    dt = pd.Timestamp(2025, 1, 1) + pd.Timedelta(days=d - 1)
    part = "early" if dt.day <= 10 else "mid" if dt.day <= 20 else "late"
    return f"{part} {MONTHS[dt.month - 1]}"


def bloom(ph, temp):
    if ph is None or not np.isfinite(temp):
        return None, None, None, None
    a, b, sd = ph
    m = a + b * temp
    d0, d1 = float(np.clip(m - sd, 1, 365)), float(np.clip(m + sd, 1, 365))
    return doy_label(d0), doy_label(d1), round(d0), round(d1)


def with_isolation(rec):
    """Flag records with no other record of the same plant within ISO_KM (often misidentified or mislocated)."""
    if len(rec) < ISO_MIN_RECORDS:
        return rec.assign(isolated=False)
    from scipy.spatial import cKDTree
    dd, _ = cKDTree(np.c_[rec.x.values, rec.y.values]).query(np.c_[rec.x.values, rec.y.values], k=2)
    return rec.assign(isolated=dd[:, 1] > ISO_KM * 1000)


def obscured_cells(rec):
    o = rec[rec.obscured.astype(bool)]
    return {(int(np.floor(la / 0.2)), int(np.floor(lo / 0.2))) for la, lo in zip(o.lat, o.lon)}


def old_groups(rec):
    """Old records with usable coordinates, grouped in ~1.5 km blocks (same grouping as 07b_local_effort.py)."""
    prec = rec[rec.precise]
    old = prec[(prec.year < OLD) & (prec.uncertainty_m.isna() | (prec.uncertainty_m <= 2000))]
    return old.groupby((old.row // 6).astype(str) + "_" + (old.col // 6).astype(str))


# ------------------------------------------------------------------ is an old population still there?
# Two kinds of evidence against an old record:
#   * people have photographed lots of plants around it in its flowering season and nobody posted it
#     (plant observations within 1.5 km since 2008, from 07b_local_effort.py, weighted by flowering months)
#   * the land around it has become farmland or city (LANDFIRE, share of land within ~1.5 km)
# A small model is fitted on every old record of every plant, using whether each one was in fact
# re-found (any record since RECENT within the known radius):
#   P(re-found) = still_there(lost) * (1 - miss(N))
#   still_there(lost) = logistic(a[plant group] + b * lost)
#   miss(N) = (1 - q0) * (UNSEEN + (1 - UNSEEN) * exp(-p * N))
# where N is flowering-season plant observations nearby, q0 the chance of re-finding it without any
# iNaturalist-style effort (herbarium collecting, surveys) and p the chance that any one observation
# nearby is of this plant if it is there (a and p are fitted per plant group). UNSEEN is an assumed share of surviving populations that sit
# where people don't walk, so piling up observations along a trail never rules them out completely
# (the data can't tell this apart from still_there, so it is fixed). For a record NOT re-found, Bayes:
#   P(still there | not re-found) = s*m / (s*m + 1 - s),  s = still_there(lost),  m = miss(N)
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit  # noqa: E402
from rpf.common import xy_to_rc  # noqa: E402
from rpf import presence  # noqa: E402
PM = presence.load()
if PM is None:
    sys.exit("data/processed/presence_model.json is missing: run scripts/11a_presence_model.py first")

from rpf import local_effort  # noqa: E402
EFF_ROWS = local_effort.load()
EFF = local_effort.monthly(EFF_ROWS)
_ag, _dev = read_grid(INTERIM / "env" / "veg_ag.tif"), read_grid(INTERIM / "env" / "veg_dev.tif")
_ok = np.isfinite(_ag) & np.isfinite(_dev)
LOST = np.clip(ndimage.uniform_filter(np.where(_ok, _ag + _dev, 0).astype(np.float32), 11) /
               np.maximum(ndimage.uniform_filter(_ok.astype(np.float32), 11), 1e-3), 0, 1)   # 11 cells ~ a 1.5 km circle
del _ag, _dev, _ok
MONTH_START = np.array([1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366])


def flowering_window(ph, temp, rec):
    d0, d1 = bloom(ph, temp)[2:]
    if d0 is None:
        d = rec.doy.dropna().values
        d0, d1 = np.percentile(d, [15, 85]) if len(d) >= 5 else (60, 180)
    return float(d0), float(d1)


def bloom_effort(r, c, d0, d1):
    """Plant observations within 1.5 km since 2008 in the flowering months (partial months pro rata)."""
    v = EFF.get((int(r), int(c)))
    if v is None:
        return np.nan
    lo, hi = MONTH_START[:-1], MONTH_START[1:]
    share = np.clip(np.minimum(hi, d1 + 1) - np.maximum(lo, d0), 0, None) / (hi - lo)
    return float((share * v).sum())


by_taxon = {k: v for k, v in occ.groupby("target")}
cal = []
for name, rec in by_taxon.items():
    rec = with_isolation(rec)
    ph = fit_phen(rec)
    obsc = obscured_cells(rec)
    rx, ry = rec.x.values, rec.y.values
    new = rec.year.fillna(0).values >= RECENT
    # its own public iNaturalist observations since 2008 are part of the nearby effort count; take them
    # out so a well-known population doesn't look like lots of effort
    own = ((rec.source == "iNaturalist") & (rec.year.fillna(0) >= 2008) & ~rec.obscured.astype(bool)).values
    inat = rec[rec.source == "iNaturalist"]
    hidden_share = float(inat.obscured.astype(bool).mean()) if len(inat) else 0.0
    for k, g in old_groups(rec):
        gx, gy = g.x.mean(), g.y.mean()
        r, c = (int(v[0]) for v in xy_to_rc(np.array([gx]), np.array([gy])))
        d0, d1 = flowering_window(ph, spring[r, c], rec)
        n_own = int((np.hypot(rx[own] - gx, ry[own] - gy) < KNOWN_R).sum())
        n = bloom_effort(r, c, d0, d1)
        cal.append(dict(taxon=name, key=k, n=max(n - n_own, 0.0) if np.isfinite(n) else np.nan, lost=float(LOST[r, c]),
                        refound=bool((np.hypot(rx[new] - gx, ry[new] - gy) < KNOWN_R).any()),
                        obsc=(int(np.floor(g.lat.mean() / 0.2)), int(np.floor(g.lon.mean() / 0.2))) in obsc,
                        iso=bool(g.isolated.all()), hidden_share=hidden_share))
cal = pd.DataFrame(cal)
# old records of some groups are found again far more often than others (lilies and orchids less often
# than mariposa lilies, fritillaries and fawn lilies), so the baseline chance is fitted per group
FATE_GROUPS = ["Calochortus", "Fritillaria", "Erythronium", "Lilium", "Orchidaceae", "other"]
_clade = pd.read_csv(PROC / "taxa.csv").set_index("name").clade
cal["grp"] = [FATE_GROUPS.index(c) if c in FATE_GROUPS else len(FATE_GROUPS) - 1 for c in cal.taxon.map(_clade).fillna("other")]
# fit on records whose fate we can see: plants whose iNaturalist records are mostly public (for plants
# iNaturalist hides, most re-finds are invisible), not in a square holding hidden records of the plant
# (one might be the re-find), and not lone outliers
D = cal[(cal.hidden_share < 0.2) & ~cal.obsc & ~cal.iso & cal.n.notna()]
_y, _N, _L, _G = D.refound.values.astype(float), D.n.values, D.lost.values, D.grp.values
UNSEEN = 0.05
NG = len(FATE_GROUPS)


def _miss(n, q0, p):
    return (1 - q0) * (UNSEEN + (1 - UNSEEN) * np.exp(-p * n))


def _nll(t):
    lp = np.asarray(t[NG + 2:2 * NG + 2])[_G]
    P = np.clip(expit(t[_G] + t[NG] * _L) * (1 - _miss(_N, expit(t[NG + 1]), np.exp(lp))), 1e-9, 1 - 1e-9)
    return -(_y * np.log(P) + (1 - _y) * np.log(1 - P)).sum()


_fit = minimize(_nll, [0.5] * NG + [-2.0, -1.0] + [np.log(0.03)] * NG, method="Powell",
                options=dict(maxiter=100000, xtol=1e-6, ftol=1e-9))
FA, FB, FQ0, FP = _fit.x[:NG], float(_fit.x[NG]), float(expit(_fit.x[NG + 1])), np.exp(_fit.x[NG + 2:2 * NG + 2])


def p_still(n, lost, grp, public=1.0):
    """`public`: share of this plant's sightings that would show up in public data. Below 1 where iNaturalist
    hides the plant's records and has hidden ones in this area: a hidden sighting could be the re-find."""
    s = expit(FA[grp] + FB * lost)
    m = _miss(np.nan_to_num(n, nan=0.0), FQ0, FP[grp] * public)
    return s * m / (s * m + 1 - s)


P_REF = float(p_still(0.0, 0.0, 0))   # an untouched Calochortus site nobody has photographed: full score
print(f"old-record fate model on {len(D)} of {len(cal)} old sites ({D.refound.mean():.0%} re-found):", flush=True)
print("  still there with no farms/city: " + ", ".join(f"{g} {expit(a):.0%}" for g, a in zip(FATE_GROUPS, FA)))
print("  observations nearby that halve the chance of having missed it: " +
      ", ".join(f"{g} {np.log(2) / p:.0f}" for g, p in zip(FATE_GROUPS, FP)))
print(f"  land fully farmed/built multiplies the odds by {np.exp(FB):.3f}; re-found without effort {FQ0:.0%}")
D = D.assign(pred=expit(FA[_G] + FB * _L) * (1 - _miss(_N, FQ0, FP[_G])),
             nb=pd.cut(D.n, [-1, 0.5, 10, 50, 200, 1000, 1e9], labels=["0", "1-10", "10-50", "50-200", "200-1000", ">1000"]),
             lb=pd.cut(D.lost, [-0.01, 0.1, 0.4, 0.7, 1.01], labels=["<10%", "10-40%", "40-70%", ">70%"]),
             gname=np.array(FATE_GROUPS)[_G])
for col, title in [("nb", "nearby flowering-season observations"), ("lb", "share of land now farmland or city"), ("gname", "plant group")]:
    print(f"observed vs fitted re-find rate by {title}:")
    print(D.groupby(col, observed=True).agg(sites=("refound", "size"), observed=("refound", "mean"), fitted=("pred", "mean")).round(2))
CAL = cal.set_index(["taxon", "key"])
pd.DataFrame(dict(group=FATE_GROUPS, still_there_untouched=expit(FA), b_lost=FB, q0=FQ0, p=FP, unseen=UNSEEN,
                  n_sites=len(D))).to_csv(PROC / "fate_model.csv", index=False)

# ------------------------------------------------------------------ main loop
rows = []
for name, tx in taxa.iterrows():
    rec = by_taxon.get(name)
    if rec is None:
        continue
    ph = fit_phen(rec)
    rec = with_isolation(rec)
    check_iso = len(rec) >= ISO_MIN_RECORDS
    prec = rec[rec.precise]
    base = dict(taxon=name, common=tx.common if isinstance(tx.common, str) else "", clade=tx.clade,
                crpr=tx.crpr if isinstance(tx.crpr, str) else "", coolness=tx.coolness, priority=tx.priority,
                favourite=bool(tx.favourite))
    obsc_cells = obscured_cells(rec)
    inat = rec[rec.source == "iNaturalist"]
    hidden_share = float(inat.obscured.astype(bool).mean()) if len(inat) else 0.0

    # ---------------- known populations (recent, precise), clustered at ~1.5 km
    recent = prec[(prec.year >= RECENT)]
    if len(recent):
        key = (recent.row // 12).astype(str) + "_" + (recent.col // 12).astype(str)      # ~3 km clusters
        for _, g in recent.groupby(key):
            g = g.sort_values("year", ascending=False)
            r, c = int(g.row.iloc[0]), int(g.col.iloc[0])
            info = site_info(r, c)
            if access_factor(info) <= 0:          # beyond the drive or walking limit
                continue
            info.update(lon=float(g.lon.iloc[0]), lat=float(g.lat.iloc[0]))
            b0, b1, bd0, bd1 = bloom(ph, info["spring_temp"])
            iso = bool(g.isolated.all())
            rows.append(dict(base, kind="known", score=tx.priority * access_factor(info) * 0.5 * (0.6 if iso else 1),
                             isolated=iso,
                             n_records=len(g), last_seen=int(g.year.max()), first_seen=int(g.year.min()),
                             ref_url=g.url.iloc[0], bloom_from=b0, bloom_to=b1, bloom_d0=bd0, bloom_d1=bd1, **info))

    # ---------------- rediscoveries
    rx, ry = rec.x.values, rec.y.values
    new_mask = rec.year.fillna(0).values >= RECENT
    for gkey, g in old_groups(rec):
        gx, gy = g.x.mean(), g.y.mean()
        d = np.hypot(rx[new_mask] - gx, ry[new_mask] - gy)
        if (d < KNOWN_R).any():
            continue
        d_recent = float(d.min() / 1000) if len(d) else None      # km to the nearest record since RECENT
        glat, glon = g.lat.mean(), g.lon.mean()
        in_obsc = (int(np.floor(glat / 0.2)), int(np.floor(glon / 0.2))) in obsc_cells
        r, c = int(g.row.iloc[0]), int(g.col.iloc[0])
        info = site_info(r, c)
        if access_factor(info) <= 0:
            continue
        info.update(lon=float(glon), lat=float(glat))
        unc_known = bool(g.uncertainty_m.notna().any())
        b0, b1, bd0, bd1 = bloom(ph, info["spring_temp"])
        fate = CAL.loc[(name, gkey)]
        hid = hidden_share if in_obsc else 0.0
        ps = float(p_still(fate.n, fate.lost, int(fate.grp), 1 - hid))
        loc = "; ".join(sorted({str(s)[:160] for s in g.locality.dropna()}))[:400]
        rows.append(dict(base, kind="rediscovery",
                         score=tx.priority * access_factor(info) * (0.5 if in_obsc else 0.8) * (1 if unc_known else 0.7) *
                         (0.6 if g.isolated.all() else 1) * ps / P_REF,
                         isolated=bool(g.isolated.all()), p_still=ps, dist_recent_km=d_recent,
                         effort_bloom=None if not np.isfinite(fate.n) else float(fate.n), land_lost=float(fate.lost),
                         hidden_share=hid,
                         n_records=len(g), last_seen=int(g.year.max()), first_seen=int(g.year.min()),
                         locality=loc, collectors="; ".join(sorted({str(s) for s in g.recorded_by.dropna()}))[:200],
                         uncertainty_m=float(g.uncertainty_m.max()) if g.uncertainty_m.notna().any() else None,
                         ref_url=g.url.iloc[0], obscured_nearby=in_obsc, bloom_from=b0, bloom_to=b1, bloom_d0=bd0, bloom_d1=bd1, **info))

    # ---------------- predicted new sites
    if name not in models.index or models.loc[name, "status"] != "ok":
        continue
    m = models.loc[name]
    f = PROC / "suitability" / f"{m.slug}.tif"
    with rasterio.open(f) as s:
        sv = s.read(1)
    r0, c0, r1, c1 = map(int, str(m.window).split(","))
    valid = sv != 255
    suit = np.where(valid, sv / 250.0, 0.0) * (1 - L["conv"][r0:r1, c0:c1])
    thr = max(float(m.thr_p10), 0.05)
    # distance (m) to known records of this taxon (precise-ish)
    known = np.zeros(suit.shape, bool)
    kr, kc = prec.row.values - r0, prec.col.values - c0
    ok = (kr >= 0) & (kr < suit.shape[0]) & (kc >= 0) & (kc < suit.shape[1])
    known[kr[ok], kc[ok]] = True
    dist_known = ndimage.distance_transform_edt(~known) * RES if known.any() else np.full(suit.shape, 1e9)
    drive = L["drive"][r0:r1, c0:c1]
    hike = L["hike"][r0:r1, c0:c1]
    cand = (suit >= thr) & (dist_known >= KNOWN_R) & (drive <= MAX_DRIVE) & (hike <= MAX_HIKE)
    if check_iso:          # stay within ISO_KM of records that have company (not lone outliers)
        sup = rec[~rec.isolated]
        sm = np.zeros(suit.shape, bool)
        sr, sc = sup.row.values - r0, sup.col.values - c0
        okk = (sr >= 0) & (sr < suit.shape[0]) & (sc >= 0) & (sc < suit.shape[1])
        sm[sr[okk], sc[okk]] = True
        if sm.any():
            cand &= ndimage.distance_transform_edt(~sm) * RES <= ISO_KM * 1000
    if not cand.any():
        print(f"{name:42s} no candidate habitat", flush=True)
        continue
    lab, n = ndimage.label(cand, structure=np.ones((3, 3)))
    sizes = np.bincount(lab.ravel())
    q = float(np.clip((m.auc_cv - 0.55) / 0.35, 0.3, 1.0)) if np.isfinite(m.auc_cv) else 0.5
    df_ = np.where(drive <= IDEAL_DRIVE, 1.0, 1.0 - 0.5 * (drive - IDEAL_DRIVE) / (MAX_DRIVE - IDEAL_DRIVE))
    acc = df_ / (1 + hike / 3.0) * LANDF[r0:r1, c0:c1]
    # how much suitable habitat surrounds the cell (shown on the map)
    nb = ndimage.uniform_filter(cand.astype(np.float32), 9) * 81
    # chance the plant grows within 1.5 km (before the local search-effort check, which needs a query per spot)
    ci = np.nonzero(cand)
    psi0 = np.zeros(suit.shape)
    psi0[ci] = presence.chance(PM, suit[ci], dist_known[ci], L["effort"][r0:r1, c0:c1][ci], presence.group_index(tx.clade))
    surf = np.where(cand, psi0 * acc, -1.0)
    # greedy local maxima at least SEP apart
    SEP = 12      # cells (3 km)
    yy, xx = np.ogrid[-SEP:SEP + 1, -SEP:SEP + 1]
    disk = (yy ** 2 + xx ** 2) <= SEP ** 2
    band = np.clip(np.searchsorted(np.array(BANDS_KM) * 1000, dist_known, side="right") - 1, 0, len(BANDS_KM) - 1)
    got = [0] * len(BANDS_KM)
    for _ in range(sum(CAND_PER_BAND) * 4):
        k = int(np.argmax(surf))
        rr, cc = divmod(k, surf.shape[1])
        if surf[rr, cc] <= 0:
            break
        a0, a1 = max(0, rr - SEP), min(surf.shape[0], rr + SEP + 1)
        b0_, b1_ = max(0, cc - SEP), min(surf.shape[1], cc + SEP + 1)
        surf[a0:a1, b0_:b1_][disk[a0 - rr + SEP:a1 - rr + SEP, b0_ - cc + SEP:b1_ - cc + SEP]] = -1
        r, c = rr + r0, cc + c0
        bd = int(band[rr, cc])
        info = site_info(r, c)
        af = access_factor(info)
        if af <= 0:
            continue
        in_obsc = (int(np.floor(info["lat"] / 0.2)), int(np.floor(info["lon"] / 0.2))) in obsc_cells
        s_here = float(suit[rr, cc])
        # score = priority x access x chance it's there (same scale as old records' chance still there, / P_REF);
        # the chance is finished after the loop, once nearby observations have been fetched
        score = tx.priority * af * float(psi0[rr, cc]) / P_REF * (0.8 if in_obsc else 1)
        b0, b1, bd0, bd1 = bloom(ph, info["spring_temp"])
        fw0, fw1 = flowering_window(ph, info["spring_temp"], rec)
        rows.append(dict(base, kind="predicted", score=float(score), suitability=s_here, threshold=thr, _psi0=float(psi0[rr, cc]),
                         _r=r, _c=c, _w0=fw0, _w1=fw1, _grp=FATE_GROUPS.index(tx.clade) if tx.clade in FATE_GROUPS else NG - 1,
                         hidden_share=0.0,
                         patch_km2=float(sizes[lab[rr, cc]] * (RES / 1000) ** 2),
                         habitat_km2_nearby=float(nb[rr, cc] * (RES / 1000) ** 2),
                         dist_known_km=float(dist_known[rr, cc] / 1000), dist_band=bd, obscured_nearby=in_obsc,
                         model_auc_cv=float(m.auc_cv) if np.isfinite(m.auc_cv) else None, model_quality=q,
                         model_top=str(m.top_predictors), search_area=search_area(cand, rr, cc, r0, c0),
                         bloom_from=b0, bloom_to=b1, bloom_d0=bd0, bloom_d1=bd1, **info))
        got[bd] += 1
        if got[bd] >= CAND_PER_BAND[bd]:
            surf[band == bd] = -1          # this distance band is full: look further out
        if all(g >= m_ for g, m_ in zip(got, CAND_PER_BAND)):
            break
    print(f"{name:42s} patches={n:5d} candidates by distance band={got}", flush=True)

sites = pd.DataFrame(rows)

# ------------------------------------------------------------------ new habitat: has anyone looked?
# A candidate where lots of plants have been photographed in the flowering season, none of them this one,
# probably doesn't hold it. Same spotting model as for old records, but the score is multiplied by the
# chance of having missed it relative to nobody looking (no land-loss part: the habitat model covers that),
# at half the fitted spotting rate. Then the best KEEP_PER_BAND candidates per plant and distance band are kept.
pred = sites.kind == "predicted"
EFF_ROWS = local_effort.fetch(list(zip(sites.loc[pred, "_r"], sites.loc[pred, "_c"])), EFF_ROWS)
EFF = local_effort.monthly(EFF_ROWS)
n_eff = np.array([bloom_effort(r, c, w0, w1) for r, c, w0, w1 in
                  sites.loc[pred, ["_r", "_c", "_w0", "_w1"]].itertuples(index=False)])
# Unlike old records, hidden iNaturalist records don't soften this: if lots of people have looked and the plant
# is there, it has most likely been posted already (hidden or not), so it isn't an undiscovered population.
p_det = FP[sites.loc[pred, "_grp"].astype(int).values] * NEW_SITE_DETECT
miss_ratio = _miss(np.nan_to_num(n_eff, nan=0.0), FQ0, p_det) / _miss(0.0, FQ0, p_det)
sites.loc[pred, "effort_bloom"] = n_eff
sites.loc[pred, "search_factor"] = miss_ratio
# chance the plant grows within 1.5 km, calibrated on Calflora finds the habitat models never saw and corrected
# for the winner's curse (11a_presence_model.py); the search factor enters as a likelihood ratio on the odds
rp, cp = sites.loc[pred, "_r"].astype(int).values, sites.loc[pred, "_c"].astype(int).values
sites.loc[pred, "p_present"] = presence.chance(
    PM, sites.loc[pred, "suitability"].values, sites.loc[pred, "dist_known_km"].values * 1000,
    L["effort"][rp, cp], [presence.group_index(c) for c in sites.loc[pred, "clade"]], miss_ratio)
sites.loc[pred, "score"] = sites.loc[pred, "score"] * sites.loc[pred, "p_present"] / sites.loc[pred, "_psi0"]
keep = ~pred
keep[pred] = (sites[pred].groupby(["taxon", "dist_band"]).score.rank(ascending=False, method="first")
              <= sites.loc[pred, "dist_band"].astype(int).map(dict(enumerate(KEEP_PER_BAND))))
print(f"new habitat: {int(pred.sum())} candidates, keeping {int((keep & pred).sum())}; search factor quantiles "
      f"{np.round(np.nanquantile(miss_ratio, [0.1, 0.5, 0.9]), 2).tolist()}", flush=True)
sites = sites[keep].drop(columns=["_r", "_c", "_w0", "_w1", "_grp", "_psi0"])
sites["score_raw"] = sites.score
# each further site of a plant counts less (per distance band, so far-out spots aren't buried under near ones)
sites["_b"] = sites.dist_band.fillna(-1)
sites["nth"] = sites.groupby(["taxon", "kind", "_b"]).score.rank(ascending=False, method="first") - 1
sites = sites.drop(columns=["_b"])
sites["score"] = sites.score_raw * DECAY ** sites.nth
# keep the best few per plant: widespread plants would otherwise fill the map with hundreds of known dots
CAP = {"known": 40, "rediscovery": 30, "predicted": max(KEEP_PER_BAND)}
sites = sites[sites.nth < sites.kind.map(CAP)].reset_index(drop=True)
sites["rank"] = sites.score.rank(ascending=False, method="first").astype(int)
sites = sites.sort_values("score", ascending=False)
sites.to_parquet(PROC / "sites.parquet")
sites.drop(columns=["search_area"], errors="ignore").to_csv(OUT / "sites.csv", index=False)
print(sites.groupby("kind").size())
pp = sites.loc[sites.kind == "predicted", "p_present"]
print("new habitat, chance it's there: 10/25/50/75/90th percentiles",
      " ".join(f"{v:.1%}" for v in np.nanquantile(pp, [.1, .25, .5, .75, .9])))
nk = sites[sites.kind != "known"]
pr = sites[sites.kind == "predicted"]
print("new habitat by distance band:", pr.groupby("dist_band").agg(sites=("score", "size"), median_chance=("p_present", "median"),
                                                                  median_km=("dist_known_km", "median")).round(3).to_dict("index"))
print("new habitat among the top 50 / 100 / 300 non-known sites:",
      " / ".join(str(int((nk.head(n).kind == "predicted").sum())) for n in (50, 100, 300)))
print(sites[sites.kind == "predicted"].head(30)[["taxon", "score", "p_present", "drive_h", "hike_mi", "dist_known_km", "suitability"]])
