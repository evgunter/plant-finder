"""Check a set of model outputs against Calflora records the models never saw.

Run it on a snapshot made *before* Calflora was added (default data/baseline_pre_calflora/,
which holds that run's occurrences.parquet, models.csv, sites.parquet and suitability/).
After Calflora becomes training data the check is no longer independent.

1. Habitat models. For each plant: Calflora records of it more than 1.5 km from anything we
   had ("finds beyond known sites") against Calflora records of *other* rare plants in the
   same area (places Calflora contributors surveyed), within 50 km of the plant's known records.
   Reported as AUC (chance a find scores above a comparison point), plain and with the
   comparison points reweighted to the same distances from known records as the finds, so
   that "near known sites" alone doesn't earn credit. Distance alone is scored for reference.
2. New-habitat sites. Share with a Calflora record of the plant within 1.5 km, against random
   places at a similar distance from known records, within the drive / hike limits, (a) anywhere
   and (b) only in habitat above the model's threshold.
3. Rediscoveries. Share of old sites with a Calflora record of the plant within 1.5 km since 2000,
   by the map's "still there" chance.

Writes outputs/calflora_check.md and data/processed/calflora_check_*.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, INTERIM, OUT, PROC, RES, ROOT, lonlat_to_xy, rc_to_xy, read_grid  # noqa: E402

BASE = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "baseline_pre_calflora"
KNOWN_R = CFG["novelty"]["known_radius_m"]
LOCAL_KM = 50
MIN_FINDS = 5
BINS_KM = [1.5, 3, 6, 12, 25, 1e9]
rng = np.random.default_rng(0)

occ = pd.read_parquet(BASE / "occurrences.parquet")
occ = occ[occ.source != "Calflora"]
sites = pd.read_parquet(BASE / "sites.parquet")
models = pd.read_csv(BASE / "models.csv").set_index("name")
cf = pd.read_parquet(INTERIM / "occ_calflora.parquet")
eff = pd.read_parquet(INTERIM / "calflora_effort.parquet")
drive = read_grid(INTERIM / "access" / "drive_hours.tif")
hike = read_grid(INTERIM / "access" / "hike_effort_mi.tif")
MAX_DRIVE, MAX_HIKE = CFG["drive"]["max_hours"], CFG["hike"]["max_trail_miles_one_way"]

known = occ[occ.precise & ~occ.obscured.astype(bool)]
good = cf[cf.uncertainty_m <= 1000]
lines = []


def say(s=""):
    print(s, flush=True)
    lines.append(s)


def auc(pos, neg, wneg=None):
    """P(random positive > random negative), ties count half; optional weights on negatives."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    w = np.ones(len(neg)) if wneg is None else np.asarray(wneg, float)
    o = np.argsort(neg)
    ns, ws = neg[o], np.cumsum(w[o])
    tot = ws[-1]
    lo = np.searchsorted(ns, pos, "left")
    hi = np.searchsorted(ns, pos, "right")
    below = np.where(lo > 0, ws[lo - 1], 0.0)
    eq = np.where(hi > 0, ws[hi - 1], 0.0) - below
    return float(np.mean((below + 0.5 * eq) / tot))


def tree_dist(tree, xy):
    if tree is None:
        return np.full(len(xy), np.inf)
    return tree.query(xy, k=1)[0]


def block_thin(df):
    """one point per 1 km block, so a big survey of one population doesn't count 100 times"""
    return df.assign(_b=(df.row // 4) * 100000 + df.col // 4).drop_duplicates("_b").drop(columns="_b")


def load_suit(name):
    m = models.loc[name]
    with rasterio.open(BASE / "suitability" / f"{m.slug}.tif") as s:
        sv = s.read(1)
    r0, c0, r1, c1 = map(int, str(m.window).split(","))
    return sv, r0, c0, max(float(m.thr_p10), 0.05)


def sample(sv, r0, c0, rows, cols):
    rr, cc = rows - r0, cols - c0
    ok = (rr >= 0) & (rr < sv.shape[0]) & (cc >= 0) & (cc < sv.shape[1])
    out = np.full(len(rows), np.nan)
    v = sv[rr[ok], cc[ok]].astype(float)
    out[ok] = np.where(v == 255, np.nan, v / 250.0)
    return out


# ------------------------------------------------------------------ 1. habitat models
say("## 1. Habitat models: Calflora finds beyond known sites")
say()
res = []
for name in sorted(good.target.unique()):
    if name not in models.index or models.loc[name, "status"] != "ok":
        continue
    kn = known[known.target == name]
    if kn.empty:
        continue
    kt = cKDTree(kn[["x", "y"]].values)
    sv, r0, c0, thr = load_suit(name)
    p = good[(good.target == name)].copy()
    p["d"] = tree_dist(kt, p[["x", "y"]].values)
    p = block_thin(p[p.d >= KNOWN_R])
    p["s"] = sample(sv, r0, c0, p.row.values, p.col.values)
    p = p.dropna(subset=["s"])
    if len(p) < MIN_FINDS:
        continue
    # comparison points: other rare plants' records, same area
    sp = " ".join(name.lower().split()[:2])
    b = eff[~eff.taxon.str.startswith(sp)].copy()
    b = b[(b.row >= r0) & (b.row < r0 + sv.shape[0]) & (b.col >= c0) & (b.col < c0 + sv.shape[1])]
    b["d"] = tree_dist(kt, b[["x", "y"]].values)
    b = block_thin(b[(b.d >= KNOWN_R) & (b.d <= LOCAL_KM * 1000)])
    b["s"] = sample(sv, r0, c0, b.row.values, b.col.values)
    b = b.dropna(subset=["s"])
    if len(b) < 20:
        continue
    # reweight comparison points to the finds' distance-from-known distribution
    pb = np.digitize(p.d / 1000, BINS_KM)
    bb = np.digitize(b.d / 1000, BINS_KM)
    pf = np.bincount(pb, minlength=len(BINS_KM) + 1) / len(pb)
    bf = np.bincount(bb, minlength=len(BINS_KM) + 1) / len(bb)
    w = np.where(bf[bb] > 0, pf[bb] / np.maximum(bf[bb], 1e-12), 0)
    pin = p[p.d <= LOCAL_KM * 1000]
    res.append(dict(
        plant=name, finds=len(pin), comparison=len(b),
        auc_habitat=auc(pin.s, b.s), auc_habitat_same_dist=auc(pin.s, b.s, w) if w.sum() > 0 else np.nan,
        auc_distance=auc(-pin.d, -b.d),
        finds_suitable=float((pin.s >= thr).mean()), comparison_suitable=float(np.average(b.s >= thr, weights=w)) if w.sum() > 0 else np.nan,
        finds_far=int((p.d > LOCAL_KM * 1000).sum()), far_suitable=float((p[p.d > LOCAL_KM * 1000].s >= thr).mean()) if (p.d > LOCAL_KM * 1000).any() else np.nan,
        auc_cv=float(models.loc[name, "auc_cv"])))
R = pd.DataFrame(res)
R = R[R.finds >= MIN_FINDS]
R.to_csv(PROC / "calflora_check_models.csv", index=False)
say(f"{len(R)} plants with at least {MIN_FINDS} Calflora finds (1 km blocks) 1.5-{LOCAL_KM} km from known sites; "
    f"{int(R.finds.sum())} finds in all.")
say()
say("| | median over plants | middle half |")
say("|---|---|---|")
for col, lab in [("auc_habitat", "Habitat score AUC"), ("auc_habitat_same_dist", "Habitat score AUC, same distances"),
                 ("auc_distance", "Distance-to-known AUC"), ("auc_cv", "Cross-validated AUC at fitting")]:
    q = R[col].quantile([.25, .5, .75])
    say(f"| {lab} | {q[.5]:.2f} | {q[.25]:.2f}-{q[.75]:.2f} |")
say(f"| Finds in habitat above the threshold | {R.finds_suitable.median():.0%} | {R.finds_suitable.quantile(.25):.0%}-{R.finds_suitable.quantile(.75):.0%} |")
say(f"| Comparison points above the threshold (same distances) | {R.comparison_suitable.median():.0%} | {R.comparison_suitable.quantile(.25):.0%}-{R.comparison_suitable.quantile(.75):.0%} |")
say()
pooled_p = (R.finds_suitable * R.finds).sum() / R.finds.sum()
say(f"Pooled: {pooled_p:.0%} of finds were in habitat above the threshold; "
    f"{(R.auc_habitat_same_dist > 0.5).mean():.0%} of plants have a same-distance AUC above 0.5.")
far = R[R.finds_far > 0]
if len(far):
    say(f"Finds more than {LOCAL_KM} km from any known site: {int(far.finds_far.sum())} across {len(far)} plants, "
        f"{(far.far_suitable * far.finds_far).sum() / far.finds_far.sum():.0%} of them above the threshold.")
say()

# ------------------------------------------------------------------ 2. new-habitat sites
say("## 2. New-habitat sites")
say()
pred = sites[sites.kind == "predicted"].copy()
pred["x"], pred["y"] = lonlat_to_xy(pred.lon.values, pred.lat.values)
hits, null_any, null_suit, n_cf = [], [], [], []
for name, g in pred.groupby("taxon"):
    pts = good[good.target == name]
    tr = cKDTree(pts[["x", "y"]].values) if len(pts) else None
    n_cf += [len(pts)] * len(g)
    h = tree_dist(tr, g[["x", "y"]].values) <= KNOWN_R
    hits += list(h)
    if name not in models.index or tr is None:
        null_any += [0.0] * len(g)
        null_suit += [0.0] * len(g)
        continue
    sv, r0, c0, thr = load_suit(name)
    kn = known[known.target == name]
    km = np.zeros(sv.shape, bool)
    kr, kc = kn.row.values - r0, kn.col.values - c0
    ok = (kr >= 0) & (kr < sv.shape[0]) & (kc >= 0) & (kc < sv.shape[1])
    km[kr[ok], kc[ok]] = True
    dk = ndimage.distance_transform_edt(~km) * RES if km.any() else np.full(sv.shape, 1e9)
    acc = (sv != 255) & (drive[r0:r0 + sv.shape[0], c0:c0 + sv.shape[1]] <= MAX_DRIVE) & \
          (hike[r0:r0 + sv.shape[0], c0:c0 + sv.shape[1]] <= MAX_HIKE) & (dk >= KNOWN_R)
    suit_ok = acc & (np.where(sv == 255, 0, sv) / 250.0 >= thr)
    for d0 in g.dist_known_km.values * 1000:
        band = (dk >= d0 / 1.5) & (dk <= d0 * 1.5)
        for pool, out in [(acc & band, null_any), (suit_ok & band, null_suit)]:
            rr, cc = np.nonzero(pool)
            if len(rr) == 0:
                out.append(np.nan)
                continue
            k = rng.choice(len(rr), size=min(60, len(rr)), replace=False)
            px, py = rc_to_xy(rr[k] + r0, cc[k] + c0)
            out.append(float((tree_dist(tr, np.c_[px, py]) <= KNOWN_R).mean()))
pred["hit"] = hits
pred["null_any"] = null_any
pred["null_suit"] = null_suit
pred["cf_records"] = n_cf
pred[["taxon", "rank", "score", "suitability", "dist_known_km", "search_factor", "lat", "lon", "hit", "null_any", "null_suit"]] \
    .to_csv(PROC / "calflora_check_newsites.csv", index=False)
cov = pred[pred.cf_records > 0]
say(f"{len(pred)} new-habitat sites; {len(cov)} are for plants with any usable Calflora records.")
say(f"Calflora record of the plant within 1.5 km: {int(pred.hit.sum())} sites "
    f"({pred.hit.mean():.1%} of all, {cov.hit.mean():.1%} of those for plants Calflora has).")
say(f"Random places at similar distances from known sites, within the drive/hike limits: "
    f"{np.nanmean(cov.null_any):.1%}; the same but only in habitat above the threshold: {np.nanmean(cov.null_suit):.1%}.")
say(f"So the chosen sites hit {cov.hit.mean() / max(np.nanmean(cov.null_any), 1e-9):.1f}x as often as random places and "
    f"{cov.hit.mean() / max(np.nanmean(cov.null_suit), 1e-9):.1f}x as often as random suitable places.")
say()
say("By distance from the nearest known site:")
say()
say("| distance | sites | hit | random | random suitable |")
say("|---|---|---|---|---|")
for lo, hi in [(1.5, 3), (3, 6), (6, 12), (12, 1e9)]:
    s = cov[(cov.dist_known_km >= lo) & (cov.dist_known_km < hi)]
    if len(s):
        say(f"| {lo:g}-{hi:g} km | {len(s)} | {s.hit.mean():.1%} | {np.nanmean(s.null_any):.1%} | {np.nanmean(s.null_suit):.1%} |".replace("-1e+09", "+"))
say()
say("By the search-effort factor (\"Looked for?\"):")
say()
say("| factor | sites | hit | random suitable |")
say("|---|---|---|---|")
for lo, hi, lab in [(0.8, 2, "lightly searched (>=0.8)"), (0.4, 0.8, "somewhat (0.4-0.8)"), (0, 0.4, "well searched (<0.4)")]:
    s = cov[(cov.search_factor >= lo) & (cov.search_factor < hi)]
    if len(s):
        say(f"| {lab} | {len(s)} | {s.hit.mean():.1%} | {np.nanmean(s.null_suit):.1%} |")
say()

# ------------------------------------------------------------------ 3. rediscoveries
say("## 3. Rediscoveries")
say()
red = sites[sites.kind == "rediscovery"].copy()
red["x"], red["y"] = lonlat_to_xy(red.lon.values, red.lat.values)
recent = cf[(cf.year >= CFG["novelty"]["rediscovery_recent_since"]) & (cf.uncertainty_m <= 2000)]
neg = cf[cf.status.isin(["Searched for but not found", "Extirpated"])]
red["refound"] = False
red["not_found"] = False
red["cf_plant"] = red.taxon.isin(set(recent.target))
for name, g in red.groupby("taxon"):
    pts = recent[recent.target == name]
    if len(pts):
        red.loc[g.index, "refound"] = tree_dist(cKDTree(pts[["x", "y"]].values), g[["x", "y"]].values) <= KNOWN_R
    nn = neg[neg.target == name]
    if len(nn):
        red.loc[g.index, "not_found"] = tree_dist(cKDTree(nn[["x", "y"]].values), g[["x", "y"]].values) <= KNOWN_R
red[["taxon", "rank", "p_still", "land_lost", "effort_bloom", "obscured_nearby", "lat", "lon", "refound", "not_found"]] \
    .to_csv(PROC / "calflora_check_rediscoveries.csv", index=False)
rc = red[red.cf_plant]
say(f"{len(red)} rediscovery sites; {len(rc)} are for plants with recent Calflora records. "
    f"{int(rc.refound.sum())} of those ({rc.refound.mean():.1%}) have a Calflora record of the plant within 1.5 km since 2000.")
say(f"AUC of the \"still there\" chance for telling these apart: {auc(rc.p_still[rc.refound], rc.p_still[~rc.refound]):.2f} "
    f"(land not built or farmed alone: {auc(-rc.land_lost[rc.refound], -rc.land_lost[~rc.refound]):.2f}; "
    f"fewer nearby observations alone: {auc(-rc.effort_bloom.fillna(0)[rc.refound], -rc.effort_bloom.fillna(0)[~rc.refound]):.2f}).")
say()
say("| \"still there\" chance | sites | refound in Calflora |")
say("|---|---|---|")
for lo, hi, lab in [(0, 0.1, "under 10% (long shot)"), (0.1, 0.2, "10-20%"), (0.2, 0.4, "20-40%"), (0.4, 1.01, "40% or more")]:
    s = rc[(rc.p_still >= lo) & (rc.p_still < hi)]
    if len(s):
        say(f"| {lab} | {len(s)} | {s.refound.mean():.1%} ({int(s.refound.sum())}) |")
say()
if red.not_found.any():
    nf = red[red.not_found]
    say(f"{len(nf)} rediscovery sites have a Calflora \"searched for but not found\" or \"extirpated\" record nearby; "
        f"their median \"still there\" chance is {nf.p_still.median():.0%}.")
else:
    say("No rediscovery site has a Calflora \"searched for but not found\" or \"extirpated\" record nearby.")

(OUT / "calflora_check.md").write_text("# Checking the pre-Calflora map against Calflora\n\n" + "\n".join(lines) + "\n")
