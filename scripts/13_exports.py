"""Exports for phones / mapping apps and the data files for the interactive map.

outputs/exports/
  new_sites.kml        predicted habitat + rediscovery sites (points), folders by plant group.
                       Small enough for Google My Maps (import into a My Map -> shows in the Google Maps app).
  search_areas.kml     search-area polygons for predicted sites (CalTopo / Gaia / Google Earth)
  known_sites.kml      recent known populations
  sites.gpx            waypoints for new sites + their trailheads (any GPS app)
  sites.geojson        everything, with all attributes
outputs/map/
  sites.json, areas.json, taxa.json   compact data for the map page
"""
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import OUT, PROC  # noqa: E402

EX = OUT / "exports"
EX.mkdir(parents=True, exist_ok=True)
MAPD = OUT / "map"
MAPD.mkdir(parents=True, exist_ok=True)

sites = pd.read_parquet(PROC / "sites.parquet").sort_values("score", ascending=False).reset_index(drop=True)
sites["id"] = np.arange(len(sites))
taxa = pd.read_csv(PROC / "taxa.csv")
taxa = taxa[taxa.selected].reset_index(drop=True)
models = pd.read_csv(PROC / "models.csv") if (PROC / "models.csv").exists() else pd.DataFrame(columns=["name"])
KIND = {"predicted": "New habitat (predicted)", "rediscovery": "Rediscovery (old record)", "known": "Known population"}
COLOR = {"predicted": "ff7a17b5", "rediscovery": "ff0d73d9", "known": "ff4f7d2e"}   # KML aabbggrr


def fnum(v, nd=1):
    return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else round(float(v), nd)


def links(r):
    la, lo = r.lat, r.lon
    out = {
        "Directions to trailhead (Google Maps)":
            f"https://www.google.com/maps/dir/?api=1&destination={r.trailhead_lat:.5f},{r.trailhead_lon:.5f}",
        "Satellite view (Google Maps)":
            f"https://www.google.com/maps/@?api=1&map_action=map&center={la:.5f},{lo:.5f}&zoom=16&basemap=satellite",
        "Topo map (CalTopo)": f"https://caltopo.com/map.html#ll={la:.5f},{lo:.5f}&z=15&b=t",
    }
    if isinstance(r.get("ref_url"), str):
        out["Original record"] = r.ref_url
    return out


def describe(r):
    p = [f"<b><i>{html.escape(r.taxon)}</i></b>" + (f" ({html.escape(r.common)})" if r.common else ""),
         f"{KIND[r.kind]} &middot; rank {int(r['rank'])}" + (f" &middot; CNPS {html.escape(r.crpr)}" if r.crpr else "")]
    if r.kind == "predicted":
        p.append(f"Habitat score {r.suitability:.2f} (threshold {r.threshold:.2f}); nearest known record "
                 f"{r.dist_known_km:.1f} km")
        if pd.notna(r.get("effort_bloom")):
            p.append(f"{r.effort_bloom:.0f} plant observations within 1.5 km in its flowering season since 2008, none of "
                     f"this plant (counted in the chance below)")
        if pd.notna(r.get("p_present")):
            p.append(f"Chance it grows within 1.5 km: about {100 * r.p_present:.0f}% (model estimate, calibrated on Calflora)"
                     if r.p_present >= 0.01 else "Chance it grows within 1.5 km: under 1% (model estimate, calibrated on Calflora)")
    if r.kind == "rediscovery":
        yrs = f"{int(r.first_seen)}" if int(r.first_seen) == int(r.last_seen) else f"{int(r.first_seen)}&ndash;{int(r.last_seen)}"
        if r.get("isolated") is True:
            p.append("Only record of this plant within 50 km: may be misidentified or mislocated.")
        near = (f" Nearest record since 2000: {r.dist_recent_km:.1f} km." if pd.notna(r.get("dist_recent_km"))
                else " No records of it since 2000.")
        p.append(f"Recorded {yrs}, nothing since nearby.{near} "
                 f"{html.escape(str(r.get('locality') or ''))}")
        if pd.notna(r.get("p_still")):
            p.append(f"Chance it is still there: about {100 * r.p_still:.0f}% "
                     f"({r.effort_bloom or 0:.0f} plant observations within 1.5 km in its flowering season since 2008; "
                     f"{100 * r.land_lost:.0f}% of the land around it is now farmland or built up)")
    p.append(f"Drive from Oakland to trailhead {r.drive_h:.1f} h ({r.dirt_mi:.1f} mi dirt road); "
             f"hike effort ~{r.hike_mi:.1f} trail-mi one way; {r.offtrail_m:.0f} m from nearest trail/road "
             f"({html.escape(r.offtrail_ease)})")
    p.append(f"{html.escape(r.terrain)}; {html.escape(r.geology)}; {r.elev_m:.0f} m; {html.escape(r.aspect)}")
    p.append(f"Land: {html.escape(r.land)}" + (f" &ndash; {html.escape(r.park)}" if isinstance(r.park, str) else "") +
             f" ({html.escape(r.access_note)})")
    if isinstance(r.bloom_from, str):
        p.append(f"Likely flowering: {r.bloom_from} &ndash; {r.bloom_to}")
    p.append(" &middot; ".join(f'<a href="{html.escape(u)}">{html.escape(k)}</a>' for k, u in links(r).items()))
    return "<br>".join(p)


def kml_doc(name, folders, styles=True):
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
           f"<name>{html.escape(name)}</name>"]
    if styles:
        for k, c in COLOR.items():
            out.append(f'<Style id="{k}"><IconStyle><color>{c}</color><scale>1.0</scale>'
                       '<Icon><href>http://maps.google.com/mapfiles/kml/shapes/placemark_circle.png</href></Icon>'
                       f'</IconStyle><LineStyle><color>{c}</color><width>2</width></LineStyle>'
                       f'<PolyStyle><color>40{c[2:]}</color></PolyStyle></Style>')
    for fname, items in folders:
        out.append(f"<Folder><name>{html.escape(fname)}</name>")
        out.extend(items)
        out.append("</Folder>")
    out.append("</Document></kml>")
    return "\n".join(out)


def point_pm(r):
    nm = f"{r.taxon} ({r.kind[0].upper()}{int(r['rank'])})"
    return (f"<Placemark><name>{html.escape(nm)}</name><styleUrl>#{r.kind}</styleUrl>"
            f"<description><![CDATA[{describe(r)}]]></description>"
            f"<Point><coordinates>{r.lon:.5f},{r.lat:.5f}</coordinates></Point></Placemark>")


def poly_pm(r):
    g = json.loads(r.search_area)
    polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
    parts = []
    for poly in polys:
        rings = ["<outerBoundaryIs><LinearRing><coordinates>" +
                 " ".join(f"{x},{y}" for x, y in poly[0]) + "</coordinates></LinearRing></outerBoundaryIs>"]
        for hole in poly[1:]:
            rings.append("<innerBoundaryIs><LinearRing><coordinates>" +
                         " ".join(f"{x},{y}" for x, y in hole) + "</coordinates></LinearRing></innerBoundaryIs>")
        parts.append("<Polygon>" + "".join(rings) + "</Polygon>")
    return (f"<Placemark><name>{html.escape(r.taxon)} search area ({int(r['rank'])})</name>"
            f"<styleUrl>#{r.kind}</styleUrl><MultiGeometry>{''.join(parts)}</MultiGeometry></Placemark>")


new = sites[sites.kind.isin(["predicted", "rediscovery"])]
# Google My Maps: <= 2000 features per layer -> keep the best 2000 new sites
new_top = new.head(2000)
folders = []
for clade, g in new_top.groupby("clade", sort=False):
    folders.append((f"{clade} ({len(g)})", [point_pm(r) for _, r in g.iterrows()]))
(EX / "new_sites.kml").write_text(kml_doc("Rare plant finder: new sites", folders))
pred = sites[(sites.kind == "predicted") & sites.search_area.notna()]
(EX / "search_areas.kml").write_text(kml_doc("Rare plant finder: search areas",
                                             [("Search areas", [poly_pm(r) for _, r in pred.iterrows()])]))
known = sites[sites.kind == "known"]
folders = [(f"{c} ({len(g)})", [point_pm(r) for _, r in g.iterrows()]) for c, g in known.groupby("clade", sort=False)]
(EX / "known_sites.kml").write_text(kml_doc("Rare plant finder: known populations", folders))

# GPX
g = ['<?xml version="1.0" encoding="UTF-8"?>',
     '<gpx version="1.1" creator="rareplant-finder" xmlns="http://www.topografix.com/GPX/1/1">']
for _, r in new.iterrows():
    nm = html.escape(f"{r['rank']} {r.taxon}")
    desc = html.escape(f"{KIND[r.kind]}; drive {r.drive_h:.1f} h; hike {r.hike_mi:.1f} mi; {r.land}")
    g.append(f'<wpt lat="{r.lat:.6f}" lon="{r.lon:.6f}"><name>{nm}</name><desc>{desc}</desc></wpt>')
    g.append(f'<wpt lat="{r.trailhead_lat:.6f}" lon="{r.trailhead_lon:.6f}"><name>{nm} trailhead</name></wpt>')
g.append("</gpx>")
(EX / "sites.gpx").write_text("\n".join(g))

# GeoJSON (all attributes)
feats = []
for _, r in sites.iterrows():
    props = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
             for k, v in r.drop(["search_area"], errors="ignore").items()}
    props = {k: (v.item() if hasattr(v, "item") else v) for k, v in props.items()}
    feats.append(dict(type="Feature", geometry=dict(type="Point", coordinates=[round(r.lon, 6), round(r.lat, 6)]),
                      properties=props))
json.dump(dict(type="FeatureCollection", features=feats), open(EX / "sites.geojson", "w"))

# ------------------------------------------------------------------ map data
tx_index = {n: i for i, n in enumerate(taxa.name)}
photos = json.load(open(MAPD / "photos.json")) if (MAPD / "photos.json").exists() else {"pos": {}}
mod = models.set_index("name") if len(models) else None
tj = []
for _, t in taxa.iterrows():
    m = mod.loc[t["name"]] if mod is not None and t["name"] in mod.index else None
    tj.append(dict(n=t["name"], c=t.common if isinstance(t.common, str) else "", g=t.clade,
                   r=t.crpr if isinstance(t.crpr, str) else "", cool=int(t.coolness), p=round(float(t.priority), 3),
                   fav=bool(t.favourite), id=int(t.inat_id), ph=photos["pos"].get(t["name"]),
                   pa=t.photo_attribution if isinstance(t.photo_attribution, str) else "",
                   auc=fnum(m.auc_cv, 2) if m is not None and "auc_cv" in m else None,
                   top=str(m.top_predictors) if m is not None and isinstance(m.get("top_predictors"), str) else "",
                   nrec=int(m.n_records) if m is not None and np.isfinite(m.get("n_records", np.nan)) else None))
# ------------------------------------------------------------------ per-plant record files for the map
# rec/<inat_id>.json: every public record with an exact-ish location (for the "one plant" view), plus the
# 0.2-degree squares where iNaturalist hides exact locations.
#   r: [lat, lon, year (0 = undated), source (0 iNat, 1 herbarium specimen, 2 other observation, 3 Calflora), count,
#       record id, uncertainty m (0 = not stated), isolated (1 = nothing else of the plant within 50 km), herbarium idx]
#   h: [south, west, count, first year, last year]   v: records too vague to map (> 5 km uncertainty)
from scipy.spatial import cKDTree  # noqa: E402
REC = MAPD / "rec"
REC.mkdir(exist_ok=True)
for f in REC.glob("*.json"):
    f.unlink()
occ = pd.read_parquet(PROC / "occurrences.parquet")
occ_by = {k: v for k, v in occ.groupby("target")}
for t in tj:
    g = occ_by.get(t["n"])
    t["nr"] = t["nh"] = 0
    if g is None or not len(g):
        continue
    g = g.copy()
    if len(g) >= 20:
        dd, _ = cKDTree(np.c_[g.x.values, g.y.values]).query(np.c_[g.x.values, g.y.values], k=2)
        g["iso"] = (dd[:, 1] > 50_000).astype(int)
    else:
        g["iso"] = 0
    obsc = g.obscured.astype(bool)
    pub = g[~obsc & (g.uncertainty_m.isna() | (g.uncertainty_m <= 5000))].copy()
    pub["src"] = np.select([pub.source == "iNaturalist", pub.source == "Calflora",
                            pub.basis.isin(["PRESERVED_SPECIMEN", "MATERIAL_SAMPLE"])], [0, 3, 1], 2)
    pub["la"], pub["lo"] = pub.lat.round(5), pub.lon.round(5)
    pub["yr"] = pub.year.fillna(0).astype(int)
    rid = pub.record_id.str.split(":").str[-1]          # Calflora ids are text (e.g. "po12345")
    pub["rid"] = [v if sc == 3 else int(v) for v, sc in zip(rid, pub.src)]
    pub["inst"] = pub.institution.where(pub.src.isin([1, 3]) & ~pub.institution.fillna("").str.lower().isin(["personal", "independent"]))
    insts = sorted(pub.inst.dropna().astype(str).unique().tolist())
    ipos = {v: i for i, v in enumerate(insts)}
    rows = []
    for (la, lo, yr, src), q in pub.groupby(["la", "lo", "yr", "src"], sort=False):
        q = q.sort_values("rid")
        u = q.uncertainty_m.max()
        inst = q.inst.dropna()
        rows.append([float(la), float(lo), int(yr), int(src), len(q), q.rid.iloc[0] if src == 3 else int(q.rid.iloc[0]),
                     0 if pd.isna(u) else int(round(u)), int(q.iso.min()), ipos[str(inst.iloc[0])] if len(inst) else -1])
    rows.sort(key=lambda r: r[2])
    hid = g[obsc & (g.source == "iNaturalist")]
    cells = []
    if len(hid):
        hs = np.floor(hid.lat.values / 0.2).astype(int)
        hw = np.floor(hid.lon.values / 0.2).astype(int)
        hy = hid.year.fillna(0).astype(int).values
        for (a, b), idx in pd.Series(range(len(hid))).groupby([hs, hw]).groups.items():
            ys = hy[list(idx)]
            ys = ys[ys > 0]
            cells.append([round(a * 0.2, 1), round(b * 0.2, 1), len(idx), int(ys.min()) if len(ys) else 0,
                          int(ys.max()) if len(ys) else 0])
    nv = int((~obsc & (g.uncertainty_m > 5000)).sum())
    t["nr"], t["nh"] = int(sum(r[4] for r in rows)), int(sum(c[2] for c in cells))
    with open(REC / f"{t['id']}.json", "w") as f:
        json.dump(dict(r=rows, h=cells, v=nv, ins=insts), f, separators=(",", ":"))
print("record files:", len(list(REC.glob("*.json"))), f"{sum(f.stat().st_size for f in REC.glob('*.json')) / 1e6:.1f} MB")

json.dump(dict(taxa=tj, photo=dict(size=photos.get("size"), w=photos.get("w"), h=photos.get("h"))),
          open(MAPD / "taxa.json", "w"), separators=(",", ":"))

recs = []
areas = {}
for _, r in sites.iterrows():
    d = dict(i=int(r.id), k=r.kind[0], t=tx_index[r.taxon], s=round(float(r.score), 4), rk=int(r["rank"]),
             la=round(r.lat, 5), lo=round(r.lon, 5), tla=round(r.trailhead_lat, 5), tlo=round(r.trailhead_lon, 5),
             d=fnum(r.drive_h, 2), dm=fnum(r.dirt_mi), h=fnum(r.hike_mi), o=fnum(r.offtrail_m, 0),
             e=r.offtrail_ease, ter=r.terrain, geo=r.geology, asp=r.aspect, el=fnum(r.elev_m, 0),
             sl=fnum(r.slope_deg, 0), ld=r.land, an=r.access_note, pk=r.park if isinstance(r.park, str) else "",
             sv=fnum(r.survey_records_km2, 1), b0=r.bloom_from if isinstance(r.bloom_from, str) else "",
             b1=r.bloom_to if isinstance(r.bloom_to, str) else "",
             bd0=fnum(r.bloom_d0, 0), bd1=fnum(r.bloom_d1, 0))
    if r.kind == "predicted":
        d.update(su=fnum(r.suitability, 2), th=fnum(r.threshold, 2), dk=fnum(r.dist_known_km, 1),
                 hk=fnum(r.habitat_km2_nearby, 2), pk2=fnum(r.patch_km2, 1), ob=bool(r.obscured_nearby),
                 q=fnum(r.model_quality, 2), ef=fnum(r.get("effort_bloom"), 0), sf=fnum(r.get("search_factor"), 2),
                 pp=fnum(r.get("p_present"), 3),
                 hs=fnum(r.get("hidden_share"), 2) or None)
        if isinstance(r.search_area, str):
            areas[int(r.id)] = json.loads(r.search_area)
    else:
        d.update(n=int(r.n_records), ls=int(r.last_seen), fs=int(r.first_seen),
                 url=r.ref_url if isinstance(r.ref_url, str) else "", iso=bool(r.get("isolated")) or None)
        if r.kind == "rediscovery":
            d.update(loc=str(r.get("locality") or ""), col=str(r.get("collectors") or ""),
                     unc=fnum(r.get("uncertainty_m"), 0), ob=bool(r.get("obscured_nearby")),
                     ps=fnum(r.get("p_still"), 3), ef=fnum(r.get("effort_bloom"), 0), lost=fnum(r.get("land_lost"), 2),
                     dr=fnum(r.get("dist_recent_km"), 1),
                     hs=fnum(r.get("hidden_share"), 2) or None)
    recs.append({k: v for k, v in d.items() if v is not None and v != ""})
# repeated strings -> indices into lookup tables (stored in taxa.json) to keep sites.json small
DICT_FIELDS = ["e", "ter", "geo", "asp", "ld", "an", "pk", "b0", "b1"]
lookup = {f: sorted({r[f] for r in recs if f in r}) for f in DICT_FIELDS}
pos = {f: {v: i for i, v in enumerate(vals)} for f, vals in lookup.items()}
for r in recs:
    for f in DICT_FIELDS:
        if f in r:
            r[f] = pos[f][r[f]]
tjd = json.load(open(MAPD / "taxa.json"))
tjd["dict"] = lookup
json.dump(tjd, open(MAPD / "taxa.json", "w"), separators=(",", ":"))
with open(MAPD / "sites.json", "w") as f:
    f.write("[\n" + ",\n".join(json.dumps(x, separators=(",", ":")) for x in recs) + "\n]")
json.dump(areas, open(MAPD / "areas.json", "w"), separators=(",", ":"))
for p in sorted(EX.iterdir()) + [MAPD / "sites.json", MAPD / "areas.json", MAPD / "taxa.json"]:
    print(f"{p.name:22s} {p.stat().st_size / 1e6:6.2f} MB")
print(sites.kind.value_counts())
