"""Climate (PRISM 1991-2020 normals), soil (ISSR-800) and geology predictors on the 250 m grid.

Climate: ppt (log), summer ppt fraction, tmean, tmin Jan, tmax Jul, vpdmax Jul and a
Thornthwaite/bucket climatic water deficit (CWD) using soil water storage from ISSR-800.
Monthly tmean (Jan-Jul) is also kept for the bloom-timing model.
Soil: clay, sand, pH, EC, CaCO3, depth, rock fragments, water storage, vertisol & poorly
drained indicators.
Geology: class fractions within ~750 m (SGMC), distance to ultramafic / serpentinite rock.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import Resampling, reproject
from scipy.ndimage import distance_transform_edt, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CRS, INTERIM, NX, NY, RAW, RES, grid_transform, write_grid, xy_to_lonlat, rc_to_xy  # noqa: E402

ENV = INTERIM / "env"
ENV.mkdir(parents=True, exist_ok=True)
TF = grid_transform()


def warp(src_path, resampling=Resampling.bilinear, band=1):
    dst = np.full((NY, NX), np.nan, np.float32)
    with rasterio.open(src_path) as src:
        src_nodata = src.nodata
        reproject(rasterio.band(src, band), dst, dst_transform=TF, dst_crs=CRS,
                  src_nodata=src_nodata, dst_nodata=np.nan, resampling=resampling)
    return dst


land = np.isfinite(rasterio.open(ENV / "elev.tif").read(1))

# ------------------------------------------------------------------ climate
P = RAW / "prism"


def prism(var, period):
    f = f"prism_{var}_us_30s_{period}_avg_30y"
    return warp(f"/vsizip/{P}/{f}.zip/{f}.tif")


ppt_m = np.stack([prism("ppt", f"2020{m:02d}") for m in range(1, 13)])
tmean_m = np.stack([prism("tmean", f"2020{m:02d}") for m in range(1, 13)])
ppt = prism("ppt", "2020")
write_grid(ENV / "ppt_log.tif", np.where(land, np.log1p(ppt), np.nan))
write_grid(ENV / "ppt_summer_frac.tif", np.where(land, ppt_m[5:8].sum(0) / np.maximum(ppt, 1), np.nan))
write_grid(ENV / "tmean.tif", np.where(land, prism("tmean", "2020"), np.nan))
write_grid(ENV / "tmin_jan.tif", np.where(land, prism("tmin", "202001"), np.nan))
write_grid(ENV / "tmax_jul.tif", np.where(land, prism("tmax", "202007"), np.nan))
write_grid(ENV / "vpdmax_jul.tif", np.where(land, prism("vpdmax", "202007"), np.nan))
for m in range(1, 8):
    write_grid(INTERIM / "phen" / f"tmean_{m:02d}.tif", np.where(land, tmean_m[m - 1], np.nan))

# ------------------------------------------------------------------ soil
S = RAW / "soil"
soil = {
    "clay": "clay_025", "sand": "sand_025", "ph": "ph_025", "ec": "ec_025", "caco3": "caco3_kg_sq_m",
    "soil_depth": "soil_depth", "rock_frag": "rf_025", "awc": "water_storage",
}
soil_arr = {}
for k, f in soil.items():
    a = warp(S / f"{f}.tif")
    soil_arr[k] = a
    if k in ("ec", "caco3"):
        a = np.log1p(np.clip(a, 0, None))
    write_grid(ENV / f"soil_{k}.tif", np.where(land, a, np.nan))
order = warp(S / "soilorder_int.tif", Resampling.nearest)
write_grid(ENV / "soil_vertisol.tif", np.where(land, uniform_filter((order == 11).astype(np.float32), 3), np.nan))
drain = warp(S / "drainage_class_int.tif", Resampling.nearest)
dr = pd.read_csv(S / "drainage_class.csv")
print(dr)
poor_codes = dr[dr.iloc[:, 0].astype(str).str.contains("oorly", case=False)].iloc[:, 1].tolist()
write_grid(ENV / "soil_poorly_drained.tif",
           np.where(land, uniform_filter(np.isin(drain, poor_codes).astype(np.float32), 3), np.nan))

# ------------------------------------------------------------------ climatic water deficit
lat = np.full((NY, NX), np.nan, np.float32)
rows = np.arange(NY)
for c0 in range(0, NX, 500):
    cc = np.arange(c0, min(NX, c0 + 500))
    R, C = np.meshgrid(rows, cc, indexing="ij")
    x, y = rc_to_xy(R, C)
    _, la = xy_to_lonlat(x, y)
    lat[:, cc] = la
mid_doy = np.array([15, 46, 74, 105, 135, 166, 196, 227, 258, 288, 319, 349])
ndays = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
phi = np.radians(lat)
T = np.where(np.isfinite(tmean_m), tmean_m, 0)
I = np.sum(np.where(T > 0, (T / 5.0) ** 1.514, 0), 0)
a = 6.75e-7 * I ** 3 - 7.71e-5 * I ** 2 + 1.792e-2 * I + 0.49239
smax = np.clip(np.nan_to_num(soil_arr["awc"], nan=15.0) * 10.0, 25, 400)      # cm -> mm
pet = np.zeros_like(T)
for m in range(12):
    decl = 0.409 * np.sin(2 * np.pi * mid_doy[m] / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(decl), -1, 1))
    L = 24 / np.pi * ws
    with np.errstate(invalid="ignore", divide="ignore"):
        pet[m] = np.where(T[m] > 0, 16 * (L / 12) * (ndays[m] / 30) * (10 * T[m] / np.maximum(I, 1e-3)) ** a, 0)
store = smax.copy()
snow = np.zeros_like(smax)
cwd = np.zeros_like(smax)
aet_tot = np.zeros_like(smax)
Pm = np.nan_to_num(ppt_m)
for year in range(3):
    if year == 2:
        cwd[:] = 0
    for m in range(12):
        cold = T[m] <= 0
        snow = np.where(cold, snow + Pm[m], snow)
        water = np.where(cold, 0, Pm[m] + snow)
        snow = np.where(cold, snow, 0)
        surplus = water - pet[m]
        wet = surplus >= 0
        store_new = np.where(wet, np.minimum(smax, store + surplus),
                             store * np.exp(np.minimum(surplus, 0) / smax))
        aet = np.where(wet, pet[m], water + (store - store_new))
        store = store_new
        if year == 2:
            cwd += pet[m] - aet
write_grid(ENV / "cwd.tif", np.where(land, cwd, np.nan))

# ------------------------------------------------------------------ geology
CLASSES = {
    "ultramafic": [], "volcanic": ["Igneous, volcanic", "Metamorphic, volcanic"],
    "intrusive": ["Igneous, intrusive", "Igneous, undifferentiated"],
    "sed_clastic": ["Sedimentary, clastic", "Sedimentary, undifferentiated", "Metamorphic, sedimentary clastic",
                    "Igneous and Sedimentary, undifferentiated", "Metamorphic and Sedimentary, undifferentiated"],
    "carbonate": ["Sedimentary, carbonate", "Metamorphic, carbonate", "Sedimentary, chemical"],
    "alluvium": ["Unconsolidated, undifferentiated"],
    "metamorphic": ["Metamorphic, gneiss", "Metamorphic, schist", "Metamorphic, undifferentiated",
                    "Metamorphic, amphibolite", "Metamorphic, other", "Igneous and Metamorphic, undifferentiated"],
    "melange": ["Melange"],
}
codes = {k: i + 1 for i, k in enumerate(CLASSES)}
geo = np.zeros((NY, NX), np.uint8)
for st in ("CA", "OR", "NV"):
    g = gpd.read_file(RAW / "geology" / st / f"{st}_geol_poly.shp").to_crs(CRS)
    lith = pd.read_csv(RAW / "geology" / st / f"{st}_lith.csv")
    lith_txt = (lith.lith2.astype(str) + " " + lith.lith3.astype(str) + " " + lith.low_lith.astype(str))
    um_units = set(lith.loc[lith.lith_rank.str.lower().eq("major") &
                            lith_txt.str.contains("Ultramafic|Serpentin|Peridot", case=False), "unit_link"])
    cls = np.zeros(len(g), np.uint8)
    for k, gens in CLASSES.items():
        cls[g.GENERALIZE.isin(gens).values] = codes[k]
    cls[(g.GENERALIZE.eq("Metamorphic, serpentinite") | g.UNIT_LINK.isin(um_units)).values] = codes["ultramafic"]
    shapes = ((geom, int(c)) for geom, c in zip(g.geometry, cls) if c > 0)
    r = rasterize(shapes, out_shape=(NY, NX), transform=TF, fill=0, dtype="uint8")
    geo = np.where(r > 0, r, geo)
    print(st, "geology rasterised")
for k, c in codes.items():
    frac = uniform_filter((geo == c).astype(np.float32), 3)
    write_grid(ENV / f"geo_{k}.tif", np.where(land, frac, np.nan))
d_um = distance_transform_edt(geo != codes["ultramafic"]) * RES / 1000.0
write_grid(ENV / "dist_ultramafic_km.tif", np.where(land, np.minimum(d_um, 50), np.nan))
write_grid(INTERIM / "geo_class.tif", geo, dtype="uint8", nodata=255)
print("climate/soil/geology done")
