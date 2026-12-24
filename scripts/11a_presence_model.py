"""Turn habitat scores into a chance that the plant grows near a new-habitat site.

A MaxEnt habitat score is a relative index, not a probability, and the top-scoring spots are
partly top because of noise (winner's curse). This calibrates it against records the models
never saw: Calflora finds, scored with the habitat models fitted *before* Calflora was added
(data/baseline_pre_calflora/). Only finds of new populations count (Calflora records at least
1.5 km from every record we already had).

For a sample of cells in each Calflora-covered plant's candidate area (California, within the
drive / walk limits, at least 1.5 km from anything we knew of):

    P(Calflora has a new population within 1.5 km) = psi x P(Calflora would have recorded it | there)
    psi = logistic(a[group] + b*logit(habitat score) + c*log(km to nearest known record)
                   + d*log(1 + plant records per km2 nearby))
    P(recorded | there) = 1 - (1 - q0) * exp(-k * n),

n = Calflora records of other rare plants within 1.5 km (where rare-plant surveys have been done;
a survey would note this one too). psi is the chance the plant grows within 1.5 km. Fitting it on
all cells, not only the top ones, says how often places with a given score really have the plant.

The map's sites are the best-looking spots, though, and those do worse than the model says (the
winner's curse). So the model is then checked on the 1,445 sites the pre-Calflora map actually
suggested in California: its odds are multiplied by each site's search factor (nobody posted
the plant despite the flowering-season observations around it) and one shift on the log-odds
is fitted there. Also checked by leaving out a fifth of the plants at a time.

Run with --cached to reuse data/interim/presence_cells.parquet. Writes data/processed/presence_model.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, INTERIM, PROC, RES, ROOT, lonlat_to_xy, rc_to_xy, read_grid, xy_to_rc  # noqa: E402
from rpf.presence import GROUPS, PATH, features, group_index  # noqa: E402

BASE = ROOT / "data" / "baseline_pre_calflora"
KNOWN_R = CFG["novelty"]["known_radius_m"]
PER_PLANT = 4000
rng = np.random.default_rng(1)

if not (BASE / "models.csv").exists() or not (INTERIM / "occ_calflora.parquet").exists():
    print(f"needs {BASE} (the pre-Calflora snapshot) and data/interim/occ_calflora.parquet; keeping the existing "
          f"{PATH.name}" if PATH.exists() else "no pre-Calflora snapshot: new-habitat sites will get no chance figure")
    sys.exit(0)

occ = pd.read_parquet(BASE / "occurrences.parquet")
occ = occ[occ.source != "Calflora"]
known = occ[occ.precise & ~occ.obscured.astype(bool)]
models = pd.read_csv(BASE / "models.csv").set_index("name")
taxa = pd.read_csv(BASE / "taxa.csv").set_index("name")
cf = pd.read_parquet(INTERIM / "occ_calflora.parquet")
cf = cf[cf.uncertainty_m <= 1000]
eff = pd.read_parquet(INTERIM / "calflora_effort.parquet")
ca = read_grid(INTERIM / "ca_mask.tif") == 1
drive = read_grid(INTERIM / "access" / "drive_hours.tif")
hike = read_grid(INTERIM / "access" / "hike_effort_mi.tif")
effort = np.nan_to_num(read_grid(INTERIM / "effort_records_per_km2.tif"), nan=0)
conv = np.clip(sum(np.nan_to_num(read_grid(INTERIM / "env" / f"veg_{k}.tif"), nan=0) for k in ("ag", "dev", "water")), 0, 1)
MAX_DRIVE, MAX_HIKE = CFG["drive"]["max_hours"], CFG["hike"]["max_trail_miles_one_way"]


def group_of(name):
    return group_index(taxa.loc[name, "clade"] if name in taxa.index else "other")


def build():
    rows = []
    eff_tree = {}
    for name in sorted(set(cf.target)):
        if name not in models.index or models.loc[name, "status"] != "ok" or pd.isna(taxa.cnps_rank.get(name)):
            continue
        m = models.loc[name]
        with rasterio.open(BASE / "suitability" / f"{m.slug}.tif") as s:
            sv = s.read(1)
        r0, c0, r1, c1 = map(int, str(m.window).split(","))
        win = (slice(r0, r1), slice(c0, c1))
        suit = np.where(sv != 255, sv / 250.0, np.nan) * (1 - conv[win])
        kn = known[known.target == name]
        km = np.zeros(sv.shape, bool)
        kr, kc = kn.row.values - r0, kn.col.values - c0
        ok = (kr >= 0) & (kr < sv.shape[0]) & (kc >= 0) & (kc < sv.shape[1])
        km[kr[ok], kc[ok]] = True
        if not km.any():
            continue
        dk = ndimage.distance_transform_edt(~km) * RES
        dom = np.isfinite(suit) & ca[win] & (dk >= KNOWN_R) & (drive[win] <= MAX_DRIVE) & (hike[win] <= MAX_HIKE) \
            & (suit >= 0.5 * max(float(m.thr_p10), 0.05))
        rr, cc = np.nonzero(dom)
        if len(rr) < 100:
            continue
        k = rng.choice(len(rr), size=min(PER_PLANT, len(rr)), replace=False)
        rr, cc = rr[k], cc[k]
        x, y = rc_to_xy(rr + r0, cc + c0)
        pts = cf[cf.target == name]
        yv = cKDTree(pts[["x", "y"]].values).query(np.c_[x, y], distance_upper_bound=KNOWN_R)[0] <= KNOWN_R
        # only finds that are new populations (not within 1.5 km of a record we already had) count as "new"
        kd = cKDTree(kn[["x", "y"]].values).query(pts[["x", "y"]].values)[0]
        newp = pts[kd >= KNOWN_R]
        yn = (cKDTree(newp[["x", "y"]].values).query(np.c_[x, y], distance_upper_bound=KNOWN_R)[0] <= KNOWN_R) \
            if len(newp) else np.zeros(len(x), bool)
        sp = " ".join(name.lower().split()[:2])
        if sp not in eff_tree:
            e = eff[~eff.taxon.str.startswith(sp)]
            eff_tree[sp] = cKDTree(e[["x", "y"]].values)
        n = np.array([len(v) for v in eff_tree[sp].query_ball_point(np.c_[x, y], KNOWN_R)])
        X = features(suit[rr, cc], dk[rr, cc], effort[rr + r0, cc + c0])
        rows.append(pd.DataFrame(dict(plant=name, grp=group_of(name), ls=X[:, 0], ld=X[:, 1], le=X[:, 2],
                                      n=n, y_any=yv.astype(int), y=yn.astype(int), auc=float(m.auc_cv),
                                      x=x, y_m=y, suit=suit[rr, cc], dk_km=dk[rr, cc] / 1000)))
        print(f"{name:42s} cells {len(rr):5d} with Calflora record nearby {int(yv.sum()):4d}, new population {int(yn.sum()):4d}",
              flush=True)
    return pd.concat(rows, ignore_index=True)


NP = len(GROUPS) + 3 + 2      # group intercepts, 3 slopes, q0, k


def unpack(t):
    return t[:len(GROUPS)], t[len(GROUPS):len(GROUPS) + 3], 1 / (1 + np.exp(-t[-2])), np.exp(t[-1])


def psi(t, D):
    a, b, _, _ = unpack(t)
    z = a[D.grp.values] + D[["ls", "ld", "le"]].values @ b
    return 1 / (1 + np.exp(-z))


def p_record(t, D):
    _, _, q0, k = unpack(t)
    return psi(t, D) * (1 - (1 - q0) * np.exp(-k * D.n.values))


def fit(D):
    y = D.y.values

    def nll(t):
        p = np.clip(p_record(t, D), 1e-9, 1 - 1e-9)
        a = t[:len(GROUPS)]
        return -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.sum((a - a.mean()) ** 2)

    t0 = np.r_[np.full(len(GROUPS), -3.0), 0.5, -0.5, 0.0, -3.0, np.log(0.05)]
    r = minimize(nll, t0, method="L-BFGS-B")
    return r.x


def table(pred, obs, edges):
    out = []
    b = np.digitize(pred, edges)
    for i in range(1, len(edges) + 1):
        s = b == i
        if s.sum():
            out.append((f"{edges[i - 1]:.0%}+" if i == len(edges) else f"{edges[i - 1]:.0%}-{edges[i]:.0%}",
                        int(s.sum()), float(pred[s].mean()), float(obs[s].mean())))
    return pd.DataFrame(out, columns=["predicted", "n", "mean predicted", "observed"])


def main():
    cache = INTERIM / "presence_cells.parquet"
    if "--cached" in sys.argv and cache.exists():
        D = pd.read_parquet(cache)
    else:
        D = build()
        D.to_parquet(cache)
    print(f"\n{len(D)} cells, {D.plant.nunique()} plants, {int(D.y.sum())} with a Calflora record of a new population nearby")
    t = fit(D)
    a, b, q0, k = unpack(t)
    print("psi slopes: logit(habitat) %.2f, log(km to known) %.2f, log(1+records/km2) %.2f" % tuple(b))
    print("baseline chance by group (habitat 0.8, 5 km from known, 10 records/km2):",
          {g: round(float(1 / (1 + np.exp(-(a[i] + b @ [np.log(4), np.log(5), np.log(11)])))), 3) for i, g in enumerate(GROUPS)})
    print(f"Calflora detection: {q0:.0%} with no rare-plant records nearby, half-way at {np.log(2) / k:.0f} records")

    # leave-plants-out check
    plants = np.array(sorted(D.plant.unique()))
    rng.shuffle(plants)
    fold = {p: i % 5 for i, p in enumerate(plants)}
    D["fold"] = D.plant.map(fold)
    D["p_cv"] = np.nan
    D["psi_cv"] = np.nan
    for f in range(5):
        tf = fit(D[D.fold != f])
        h = D.fold == f
        D.loc[h, "p_cv"] = p_record(tf, D[h])
        D.loc[h, "psi_cv"] = psi(tf, D[h])
    print("\nheld-out plants: chance of a Calflora record nearby, predicted vs observed")
    print(table(D.p_cv.values, D.y.values, [0, .005, .01, .02, .05, .1, .2]).to_string(index=False))
    # by model quality
    D["aq"] = pd.cut(D.auc, [0, .75, .85, 1], labels=["AUC<0.75", "0.75-0.85", ">0.85"])
    print(D.groupby("aq", observed=True).apply(lambda g: pd.Series(dict(pred=g.p_cv.mean(), obs=g.y.mean()))).round(4))

    # the sites the pre-Calflora map suggested (the top of the list: winner's curse check)
    S = pd.read_csv(PROC / "calflora_check_newsites.csv")
    S = S[S.taxon.isin(set(D.plant))]
    S["x"], S["y"] = lonlat_to_xy(S.lon.values, S.lat.values)
    r, c = xy_to_rc(S.x.values, S.y.values)
    S["ls"], S["ld"], S["le"] = features(S.suitability.values, S.dist_known_km.values * 1000, effort[r, c]).T
    S["grp"] = [group_of(n) for n in S.taxon]
    sp_n = []
    for name, x, y in zip(S.taxon, S.x, S.y):
        sp = " ".join(name.lower().split()[:2])
        e = eff[~eff.taxon.str.startswith(sp)]
        sp_n.append(len(cKDTree(e[["x", "y"]].values).query_ball_point([x, y], KNOWN_R)))
    S["n"] = sp_n
    trees, hn = {}, []
    for name, x, y in zip(S.taxon, S.x, S.y):
        if name not in trees:
            pts, kn = cf[cf.target == name], known[known.target == name]
            newp = pts[cKDTree(kn[["x", "y"]].values).query(pts[["x", "y"]].values)[0] >= KNOWN_R] if len(kn) else pts
            trees[name] = cKDTree(newp[["x", "y"]].values) if len(newp) else None
        hn.append(trees[name] is not None and trees[name].query([x, y], distance_upper_bound=KNOWN_R)[0] <= KNOWN_R)
    S["hit_any"], S["hit"] = S.hit, hn
    S = S[ca[r, c]].copy()
    S.to_parquet(INTERIM / "presence_check_sites.parquet")
    S["p"] = p_record(t, S)
    S["psi"] = psi(t, S)
    print(f"\npre-Calflora map's new-habitat sites (California, Calflora-covered plants): {len(S)}")
    print(f"  model as fitted: predicted chance of a new-population Calflora record nearby {S.p.mean():.2%}, "
          f"observed {S.hit.mean():.2%} ({int(S.hit.sum())})")

    # Winner's curse: the map picks the best-looking spots, which on average are worse than the model says. Its
    # odds are also multiplied by the site's search factor (the likelihood ratio of nobody having posted the plant
    # despite the flowering-season observations around it; the model above only knows regional effort). One shift
    # on the log-odds is then fitted on these sites.
    det = 1 - (1 - q0) * np.exp(-k * S.n.values)
    lp = np.log(S.psi / (1 - S.psi)).values + np.log(np.clip(S.search_factor.fillna(1).values, 1e-3, 1))
    h = S.hit.values.astype(float)

    def nll_s(sh):
        p = np.clip(det / (1 + np.exp(-(lp + sh[0]))), 1e-9, 1 - 1e-9)
        return -np.sum(h * np.log(p) + (1 - h) * np.log(1 - p))

    shift = float(minimize(nll_s, [0.0], method="Nelder-Mead").x[0])
    grid = np.linspace(shift - 1.5, shift + 1.5, 301)
    prof = np.array([nll_s([g]) for g in grid])
    ci = grid[prof <= prof.min() + 1.92]
    S["chance"] = 1 / (1 + np.exp(-(lp + shift)))
    S["p_final"] = S.chance * det
    print(f"  winner's-curse shift on the log-odds {shift:.2f} (odds x {np.exp(shift):.2f}, 95% interval "
          f"x {np.exp(ci.min()):.2f}-{np.exp(ci.max()):.2f})")
    print("  after it, predicted vs observed new-population records near these sites:")
    print(table(S.p_final.values, h, [0, .005, .01, .02, .05]).to_string(index=False))
    q = np.quantile(S.chance, [.1, .25, .5, .75, .9])
    print("  chance the plant grows within 1.5 km, 10/25/50/75/90th percentiles:", " ".join(f"{v:.1%}" for v in q))
    S["cb"] = pd.cut(S.chance, [0, .02, .05, .1, .2, 1])
    print(S.groupby("cb", observed=True).agg(sites=("hit", "size"), mean_chance=("chance", "mean"),
                                             pred_record=("p_final", "mean"), obs_record=("hit", "mean")).round(4))

    PATH.write_text(json.dumps(dict(
        groups=GROUPS, a=a.tolist(), b=b.tolist(), shift=shift, shift_ci=[float(ci.min()), float(ci.max())],
        q0=float(q0), k=float(k),
        features=["logit(habitat score x (1 - farm/city/water share))", "log(km to nearest known record, 1.5-150)",
                  "log(1 + plant records per km2, smoothed)"],
        fitted_on=dict(cells=int(len(D)), plants=int(D.plant.nunique()), calflora_new_population_hits=int(D.y.sum())),
        check_sites=dict(n=int(len(S)), hits=int(h.sum()), observed=float(h.mean()), predicted_before=float(S.p.mean()),
                         predicted_after=float(S.p_final.mean()), median_chance=float(np.median(S.chance)))), indent=1))
    print("wrote", PATH)


if __name__ == "__main__":
    main()
