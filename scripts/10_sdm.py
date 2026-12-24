"""Per-taxon habitat (species distribution) models.

Steps
  stack   build a memory-mapped predictor matrix (cells x predictors) after filling small gaps and
          dropping highly correlated predictors
  occ     clean / combine occurrence records -> data/processed/occurrences.parquet
  fit     MaxEnt (elapid) per taxon with a target-group (survey-effort weighted) background,
          spatially blocked cross-validation, prediction within 75 km of known records.
          -> data/processed/suitability/<slug>.tif (uint8, 0-250 = cloglog*250) + models.csv
"""
import json
import re
import sys
import time
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import (CFG, CRS, INTERIM, NX, NY, PROC, RES, XMIN, YMAX, lonlat_to_xy, read_grid,  # noqa: E402
                        xy_to_rc)

warnings.filterwarnings("ignore")
ENV = INTERIM / "env"
STACK = INTERIM / "stack_f32.npy"
META = INTERIM / "stack_meta.json"
SUIT = PROC / "suitability"
SUIT.mkdir(parents=True, exist_ok=True)

# predictor preference order (earlier ones are kept when two are highly correlated)
PREDICTORS = [
    "cwd", "ppt_log", "tmin_jan", "tmax_jul", "ppt_summer_frac", "vpdmax_jul", "tmean",
    "slope", "steep_frac", "slope_p90", "rough", "northness", "eastness", "swness", "tpi_750", "tpi_3k",
    "soil_clay", "soil_sand", "soil_ph", "soil_ec", "soil_caco3", "soil_soil_depth", "soil_rock_frag",
    "soil_awc", "soil_vertisol", "soil_poorly_drained",
    "geo_ultramafic", "dist_ultramafic_km", "geo_volcanic", "geo_intrusive", "geo_sed_clastic",
    "geo_carbonate", "geo_alluvium", "geo_metamorphic", "geo_melange",
    "veg_forest", "veg_woodland", "veg_dense_shrub", "veg_open_shrub", "veg_herb", "veg_sparse",
    "veg_riparian", "veg_ag", "veg_dev", "veg_serpentine",
]


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ------------------------------------------------------------------ stack
def build_stack():
    from scipy.ndimage import distance_transform_edt
    land = np.isfinite(read_grid(ENV / "ppt_log.tif")) & np.isfinite(read_grid(ENV / "elev.tif"))
    water = np.nan_to_num(read_grid(ENV / "veg_water.tif"), nan=0) > 0.9
    land &= ~water
    idx = np.flatnonzero(land.ravel())
    print("land cells", len(idx))
    rng = np.random.default_rng(0)
    samp = rng.choice(len(idx), 300_000, replace=False)
    cols = {}
    for p in PREDICTORS:
        a = read_grid(ENV / f"{p}.tif").astype(np.float32)
        bad = land & ~np.isfinite(a)
        if bad.any():
            # fill gaps with nearest valid value
            _, (ir, ic) = distance_transform_edt(~np.isfinite(a), return_indices=True)
            a = a[ir, ic]
        cols[p] = a.ravel()[idx]
        print(f"{p:22s} filled {bad.sum():>9d}", flush=True)
    S = np.stack([cols[p][samp] for p in PREDICTORS], 1)
    C = np.corrcoef(S, rowvar=False)
    keep = []
    for i, p in enumerate(PREDICTORS):
        if all(abs(C[i, PREDICTORS.index(q)]) < 0.85 for q in keep):
            keep.append(p)
        else:
            other = max(keep, key=lambda q: abs(C[i, PREDICTORS.index(q)]))
            print(f"drop {p} (r={C[i, PREDICTORS.index(other)]:.2f} with {other})")
    M = np.lib.format.open_memmap(STACK, mode="w+", dtype=np.float32, shape=(len(idx), len(keep)))
    for j, p in enumerate(keep):
        M[:, j] = cols[p]
    M.flush()
    np.save(INTERIM / "stack_cells.npy", idx.astype(np.int64))
    json.dump(dict(predictors=keep), open(META, "w"))
    print("kept", len(keep), "predictors")


# ------------------------------------------------------------------ occurrences
BAD_ISSUES = ("ZERO_COORDINATE", "COORDINATE_INVALID", "COORDINATE_OUT_OF_RANGE", "COUNTRY_COORDINATE_MISMATCH",
              "PRESUMED_SWAPPED_COORDINATE", "PRESUMED_NEGATED_LONGITUDE", "PRESUMED_NEGATED_LATITUDE",
              "COORDINATE_CENTROID_OF_COUNTY", "COORDINATE_CENTROID_OF_STATE")
# Pl@ntNet (photo-ID app) datasets in GBIF: identifications are mostly automatic and garden plants are not
# separated from wild ones, so rare and widely planted species (Romneya, Carpenteria) pick up many false records
BAD_DATASETS = {"14d5676a-2c54-4f94-9023-1e8dcd822aa0": "Pl@ntNet automatically identified occurrences",
                "7a3679ef-5582-4aaa-81f0-8c2545cafc81": "Pl@ntNet observations"}


CULT_STRONG = re.compile(r"(?i)((?<!un)cultivat|\bgrown (at|in|from)\b|greenhouse|seed ?bed|\bbed \d|\bplanted\b|"
                         r"garden of|\bs garden\b|\bpurdy('s|\ss)\b|'s garden|\bin garden\b|private garden|home garden|transplanted)")
CULT_WEAK = re.compile(r"(?i)(botanic(al)? gardens?|bot\. ?gard|botany garden|arboretum|nursery|descanso|huntington garden|"
                       r"strybing|blake garden|mission garden|brandegee garden|monte mar)")
WILD_WORDS = re.compile(r"(?i)\b(above|below|near|around|behind|beyond|west|east|north|south|slopes?|cyn|canyon|"
                        r"trail|ridge|hills?|creek|road|rd|mi|miles?|km|fields?)\b|not planted|\[natural")


def is_cultivated(s):
    """Locality text says the specimen came from a garden, nursery or greenhouse rather than the wild."""
    if not isinstance(s, str) or not s:
        return False
    if re.search(r"(?i)not planted|\[natural", s):
        return False
    if CULT_STRONG.search(s):
        return True
    return bool(CULT_WEAK.search(s)) and not WILD_WORDS.search(s)


def build_occ():
    inat = pd.read_parquet(INTERIM / "occ_inat.parquet")
    gbif = pd.read_parquet(INTERIM / "occ_gbif.parquet")
    gbif = gbif[~gbif.basis.isin(["FOSSIL_SPECIMEN", "LIVING_SPECIMEN"])]
    gbif = gbif[~gbif.issues.fillna("").str.contains("|".join(BAD_ISSUES))]
    bad = gbif.dataset.isin(set(BAD_DATASETS))
    print("dropping", int(bad.sum()), "Pl@ntNet records")
    gbif = gbif[~bad]
    inat["year"] = pd.to_datetime(inat.date, errors="coerce").dt.year
    parts = [inat, gbif]
    cfp = INTERIM / "occ_calflora.parquet"      # from 03b_calflora.py, if Calflora downloads exist
    if cfp.exists():
        cf = pd.read_parquet(cfp)
        gone = cf.status.isin(["Searched for but not found", "Extirpated"])
        print(f"Calflora: {len(cf)} records, {int(cf.dup.sum())} already here, {int(gone.sum())} not-found / extirpated")
        parts.append(cf[~cf.dup & ~gone].drop(columns=["dup", "dup_of", "status", "n_plants", "x", "y", "row", "col"]))
    occ = pd.concat(parts, ignore_index=True)
    occ = occ.dropna(subset=["lat", "lon"])
    occ["date"] = occ.date.astype(str).replace({"None": None, "nan": None})
    occ["year"] = pd.to_numeric(occ.year, errors="coerce")
    occ["uncertainty_m"] = pd.to_numeric(occ.uncertainty_m, errors="coerce")
    # GBIF iNat-derived duplicates are excluded at download; drop exact duplicate specimens
    occ = occ.drop_duplicates(subset=["target", "lat", "lon", "date", "source", "catalog"])
    x, y = lonlat_to_xy(occ.lon.values, occ.lat.values)
    occ["x"], occ["y"] = x, y
    r, c = xy_to_rc(x, y)
    occ["row"], occ["col"] = r, c
    occ = occ[(r >= 0) & (r < NY) & (c >= 0) & (c < NX)]
    # garden-grown specimens (botanic gardens, nurseries, greenhouse-grown bulbs) are not wild populations
    cult = occ.locality.map(is_cultivated)
    print("dropping", int(cult.sum()), "cultivated specimens")
    occ = occ[~cult]
    # coordinates that are really a town / county / state centre: one point shared by many
    # different plants with no stated uncertainty, or coordinates with one decimal or fewer
    k = occ.lat.round(4).astype(str) + "," + occ.lon.round(4).astype(str)
    shared = occ.groupby(k).target.transform("nunique") >= 8
    coarse = ((occ.lat * 10).round(6) % 1 == 0) & ((occ.lon * 10).round(6) % 1 == 0)
    centroid = occ.uncertainty_m.isna() & (occ.source != "iNaturalist") & (shared | coarse)
    print("treating", int(centroid.sum()), "records as imprecise (place-centre coordinates)")
    occ["precise"] = (~occ.obscured.astype(bool)) & (occ.uncertainty_m.isna() | (occ.uncertainty_m <= 5000)) & ~centroid
    occ["train"] = (~occ.obscured.astype(bool)) & ~centroid & (
        occ.uncertainty_m.isna() | (occ.uncertainty_m <= CFG["modelling"]["max_coord_uncertainty_m"]))
    occ.to_parquet(PROC / "occurrences.parquet")
    print(occ.groupby("source").size(), len(occ))


# ------------------------------------------------------------------ models
G = {}


def init_worker():
    G["X"] = np.load(STACK, mmap_mode="r")
    G["cells"] = np.load(INTERIM / "stack_cells.npy")
    G["pos"] = np.full(NY * NX, -1, np.int64)
    G["pos"][G["cells"]] = np.arange(len(G["cells"]))
    G["effort"] = np.nan_to_num(read_grid(INTERIM / "effort_smooth.tif"), nan=0).ravel()
    G["preds"] = json.load(open(META))["predictors"]


def extent_mask(cells_flat, buffer_km):
    """Cells within buffer_km of any record cell (computed on a 2.5 km coarse grid)."""
    from scipy.ndimage import distance_transform_edt
    f = 10
    cr, cc = np.divmod(cells_flat, NX)
    ny, nx = NY // f + 1, NX // f + 1
    m = np.zeros((ny, nx), bool)
    m[cr // f, cc // f] = True
    d = distance_transform_edt(~m) * RES * f / 1000
    near = d <= buffer_km
    R, C = np.divmod(G["cells"], NX)
    return G["cells"][near[R // f, C // f]]


def fit_taxon(args):
    name, rec, min_cells = args
    import elapid
    from sklearn.cluster import KMeans
    from sklearn.metrics import roc_auc_score
    t0 = time.time()
    out = dict(name=name, slug=slug(name))
    X, pos = G["X"], G["pos"]
    flat = (rec.row.values * NX + rec.col.values).astype(np.int64)
    tr = rec.train.values & (pos[flat] >= 0)
    pres_cells = np.unique(flat[tr])
    out["n_records"] = len(rec)
    out["n_train_cells"] = len(pres_cells)
    if len(pres_cells) < min_cells:
        out["status"] = "too few precise records"
        return out
    ext = extent_mask(pres_cells, CFG["modelling"]["extent_buffer_km"])
    rng = np.random.default_rng(42)
    w = np.sqrt(G["effort"][ext]) + 0.05 * (np.sqrt(np.median(G["effort"][ext][G["effort"][ext] > 0]))
                                            if (G["effort"][ext] > 0).any() else 1)
    nbg = int(min(CFG["modelling"]["n_background"], max(2000, len(ext) // 3)))
    bg = rng.choice(ext, size=nbg, replace=False, p=w / w.sum())
    bg = np.setdiff1d(bg, pres_cells)
    Xp, Xb = X[pos[pres_cells]], X[pos[bg]]
    xx = np.vstack([Xp, Xb]).astype(np.float64)
    yy = np.r_[np.ones(len(Xp)), np.zeros(len(Xb))]
    n = len(pres_cells)
    if n < 6:            # favourites only: very little data, keep the model as simple as possible
        ft, beta = ["linear"], 3.0
    elif n < 10:
        ft, beta = ["linear", "quadratic"], 3.0
    elif n < 25:
        ft, beta = ["linear", "quadratic", "hinge"], 2.0
    elif n < 80:
        ft, beta = ["linear", "quadratic", "hinge"], 1.5
    else:
        ft, beta = ["linear", "quadratic", "hinge"], 1.0

    def model():
        return elapid.MaxentModel(feature_types=ft, beta_multiplier=beta, n_hinge_features=8,
                                  n_cpus=1, use_sklearn=True, random_state=0)

    # spatially blocked CV: k-means clusters of presences, background to nearest centre
    aucs = []
    if n >= 10:
        k = int(min(5, n // 4)) if n >= 12 else 2
        pr, pc = np.divmod(pres_cells, NX)
        br, bc = np.divmod(bg, NX)
        km = KMeans(k, n_init=5, random_state=0).fit(np.c_[pr, pc])
        fp = km.labels_
        fb = km.predict(np.c_[br, bc])
        folds = np.r_[fp, fb]
        for f in range(k):
            te = folds == f
            if yy[te].sum() < 2 or (1 - yy[te]).sum() < 20 or yy[~te].sum() < 4:
                continue
            m = model()
            m.fit(xx[~te], yy[~te])
            aucs.append(roc_auc_score(yy[te], m.predict(xx[te])))
    m = model()
    m.fit(xx, yy)
    p_tr = m.predict(Xp.astype(np.float64))
    out["auc_train"] = float(roc_auc_score(yy, m.predict(xx)))
    out["auc_cv"] = float(np.mean(aucs)) if aucs else np.nan
    out["thr_p10"] = float(np.percentile(p_tr, 10))
    out["thr_min"] = float(p_tr.min())
    # predict on the extent, write a windowed uint8 GeoTIFF
    R, C = np.divmod(ext, NX)
    r0, r1, c0, c1 = R.min(), R.max() + 1, C.min(), C.max() + 1
    arr = np.full((r1 - r0, c1 - c0), 255, np.uint8)
    pred = np.empty(len(ext), np.float32)
    for i in range(0, len(ext), 100_000):
        sl = slice(i, i + 100_000)
        pred[sl] = m.predict(X[pos[ext[sl]]].astype(np.float64))
    arr[R - r0, C - c0] = np.clip(np.round(pred * 250), 0, 250).astype(np.uint8)
    from rasterio.transform import from_origin
    tf = from_origin(XMIN + c0 * RES, YMAX - r0 * RES, RES, RES)
    with rasterio.open(SUIT / f"{out['slug']}.tif", "w", driver="GTiff", width=arr.shape[1], height=arr.shape[0],
                       count=1, dtype="uint8", crs=CRS, transform=tf, nodata=255, compress="deflate") as dst:
        dst.write(arr, 1)
    # variable importance: drop in train AUC-ish via permutation on presences+bg sample
    imp = {}
    base = out["auc_train"]
    for j, p in enumerate(G["preds"]):
        xp = xx.copy()
        xp[:, j] = rng.permutation(xp[:, j])
        imp[p] = base - roc_auc_score(yy, m.predict(xp))
    top = sorted(imp.items(), key=lambda kv: -kv[1])[:6]
    out["top_predictors"] = ";".join(f"{k}:{v:.3f}" for k, v in top)
    out["window"] = f"{r0},{c0},{r1},{c1}"
    out["n_extent"] = len(ext)
    out["n_bg"] = len(bg)
    out["features"] = "+".join(ft)
    out["beta"] = beta
    out["status"] = "ok"
    out["secs"] = round(time.time() - t0, 1)
    return out


def run_models(only=None):
    taxa = pd.read_csv(PROC / "taxa.csv")
    taxa = taxa[taxa.selected]
    occ = pd.read_parquet(PROC / "occurrences.parquet")
    groups = {k: v for k, v in occ.groupby("target")}
    jobs = []
    favs = set(taxa.name[taxa.favourite.astype(bool)])
    for name in taxa.name:
        if only and name not in only:
            continue
        rec = groups.get(name)
        if rec is None:
            continue
        min_cells = 4 if name in favs else CFG["modelling"]["min_presence_cells"]
        jobs.append((name, rec[["row", "col", "train"]].reset_index(drop=True), min_cells))
    jobs.sort(key=lambda j: -len(j[1]))   # big ones first for load balancing
    res_path = PROC / "models.csv"
    done = pd.read_csv(res_path) if res_path.exists() else None
    if done is not None:
        if only:      # refit the named taxa, keep everything else
            done = done[~done.name.isin(only)]
        else:         # resume: skip taxa already fitted
            jobs = [j for j in jobs if j[0] not in set(done.name)]
    rows = [] if done is None else done.to_dict("records")
    with Pool(4, initializer=init_worker) as p:
        for out in p.imap_unordered(fit_taxon, jobs):
            rows.append(out)
            print(f"{out['name']:45s} {out.get('status')} n={out.get('n_train_cells')} "
                  f"cv={out.get('auc_cv', float('nan')):.3f} {out.get('secs', '')}s", flush=True)
            pd.DataFrame(rows).to_csv(res_path, index=False)
    print("models done")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "stack":
        build_stack()
    elif step == "occ":
        build_occ()
    elif step == "fit":
        names = sys.argv[2:]
        if len(names) == 1 and names[0].startswith("@"):        # @file: one taxon name per line
            names = [n.strip() for n in open(names[0][1:]) if n.strip()]
        run_models(names or None)
