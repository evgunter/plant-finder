"""Access layers on the 250 m grid.

1. Road classes rasterised from Overture/OSM segments:
     car_road   paved roads, plus graded dirt/gravel roads that are not tracks and not private
     dirt_road  the unpaved subset of car_road
     trail      paths, footways, bridleways, tracks (high-clearance / gated roads count as trails)
2. Drive time (hours) from the origin (Oakland) along car roads.
3. Hike effort (equivalent trail miles, one way) from the nearest car road, where off-trail
   travel costs more depending on vegetation (chaparral is brutal, grassland easy) and slope.
4. For every cell: drive time to its trailhead, hike effort, distance to the nearest
   trail/road (off-trail distance) and an off-trail navigability rating.

Outputs in data/interim/access/.
"""
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
from rasterio.features import rasterize
from scipy.ndimage import distance_transform_edt
from skimage.graph import MCP_Geometric

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import CFG, CRS, INTERIM, NX, NY, RES, grid_transform, lonlat_to_xy, read_grid, write_grid, xy_to_rc  # noqa: E402

A = INTERIM / "access"
A.mkdir(parents=True, exist_ok=True)
TF = grid_transform()

SPEED = {  # km/h on paved surface
    "motorway": 100, "trunk": 85, "primary": 70, "secondary": 60, "tertiary": 50,
    "unclassified": 40, "residential": 35, "living_street": 20, "service": 20, "unknown": 30,
}
UNPAVED = {"unpaved", "gravel", "dirt", "compacted", "fine_gravel", "ground", "earth", "sand", "grass", "mud",
           "rock", "pebblestone"}
TRAIL_CLASSES = {"path", "footway", "bridleway", "track", "steps", "cycleway", "pedestrian"}


def road_layers():
    """Rasterise roads/trails in slices of ~500k segments to keep memory modest."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(INTERIM / "roads.parquet")
    car_speed = np.zeros((NY, NX), np.float32)
    paved_speed = np.zeros((NY, NX), np.float32)
    trail_r = np.zeros((NY, NX), np.uint8)
    cols = ["class", "subclass", "surface", "car_denied", "foot_denied", "geometry"]
    n_car = n_trail = 0
    for batch in pf.iter_batches(batch_size=500_000, columns=cols):
        df = batch.to_pandas()
        df = df[~df.subclass.isin(["driveway", "sidewalk", "crosswalk"])]
        df = df.reset_index(drop=True)
        roads = gpd.GeoDataFrame(df, geometry=gpd.GeoSeries.from_wkb(df.geometry.values, crs="EPSG:4326")).to_crs(CRS)
        cls = roads["class"].fillna("unknown")
        surf = roads.surface.fillna("")
        denied = roads.car_denied.astype(bool)
        foot_denied = roads.foot_denied.astype(bool)
        unpaved = surf.isin(UNPAVED)
        unknown_dirt = (cls == "unknown") & (surf != "paved")
        car = cls.isin(SPEED.keys()) & ~denied & ~unknown_dirt
        # tracks (high-clearance / 4WD) and roads closed to cars are walkable unless closed to people
        trail = (cls.isin(TRAIL_CLASSES) | (cls.isin(SPEED.keys()) & (denied | unknown_dirt))) & ~foot_denied
        speed = np.array([SPEED.get(c, 30) for c in cls], dtype=float)
        speed = np.where(unpaved, np.minimum(speed, 30), speed)
        n_car += int(car.sum())
        n_trail += int(trail.sum())

        def ras(mask, values=None, dtype="float32"):
            geoms = roads.geometry[mask.values].values
            vals = values[mask.values] if values is not None else np.ones(int(mask.sum()))
            if len(geoms) == 0:
                return np.zeros((NY, NX), dtype)
            order = np.argsort(vals)   # later shapes overwrite earlier -> fastest wins
            shapes = ((geoms[i], float(vals[i])) for i in order)
            return rasterize(shapes, out_shape=(NY, NX), transform=TF, fill=0, all_touched=True, dtype=dtype)

        np.maximum(car_speed, ras(car, speed), out=car_speed)
        np.maximum(paved_speed, ras(car & ~unpaved, speed), out=paved_speed)
        np.maximum(trail_r, ras(trail, dtype="uint8"), out=trail_r)
        del roads, df
        print("roads batch done", n_car, n_trail, flush=True)
    write_grid(A / "car_speed.tif", car_speed)
    write_grid(A / "paved.tif", (paved_speed > 0).astype(np.float32))
    write_grid(A / "trail.tif", trail_r.astype(np.float32))
    return car_speed, paved_speed > 0, trail_r > 0


def pointer_jump(src_idx):
    """Resolve each cell's predecessor chain to its source (pointer jumping)."""
    p = src_idx.copy()
    for _ in range(40):
        q = p[p]
        if np.array_equal(q, p):
            break
        p = q
    return p


def main():
    car_speed, paved, trail = road_layers()
    land = np.isfinite(read_grid(INTERIM / "env" / "ppt_log.tif"))

    # ------------------------------------------------ drive time
    car = car_speed > 0
    cost = np.where(car, 3.6 / np.maximum(car_speed, 1) * RES, 3.6 / 0.5 * RES).astype(np.float64)  # seconds/cell
    ox, oy = lonlat_to_xy(CFG["origin"]["lon"], CFG["origin"]["lat"])
    r0, c0 = xy_to_rc(ox, oy)
    # snap origin to nearest car road cell
    rr, cc = np.nonzero(car[r0 - 20:r0 + 21, c0 - 20:c0 + 21])
    k = np.argmin((rr - 20) ** 2 + (cc - 20) ** 2)
    start = (int(r0 - 20 + rr[k]), int(c0 - 20 + cc[k]))
    mcp = MCP_Geometric(cost, fully_connected=True)
    drive_s, dtb = mcp.find_costs([start])
    drive_h = (drive_s / 3600.0).astype(np.float32)
    drive_h[~car] = np.nan
    write_grid(A / "drive_hours_roads.tif", drive_h)
    # miles of unpaved driving along each route (tree prefix sum by pointer jumping)
    doff = np.array(mcp.offsets)
    flat = np.arange(NY * NX, dtype=np.int64)
    t = dtb.ravel()
    ok = t >= 0
    pred = flat.copy()
    r_, c_ = np.divmod(flat[ok], NX)
    pred[ok] = (r_ - doff[t[ok], 0].astype(np.int64)) * NX + (c_ - doff[t[ok], 1].astype(np.int64))
    val = ((car & ~paved).ravel() * RES / 1609.34).astype(np.float64)
    p = pred.copy()
    for _ in range(40):
        notroot = p != flat
        if not notroot.any():
            break
        val = val + np.where(notroot, val[p], 0)
        p = np.where(notroot, p[p], p)
    dirt_mi = val.reshape(NY, NX).astype(np.float32)
    dirt_mi[~car] = np.nan
    write_grid(A / "dirt_miles_roads.tif", dirt_mi)
    print("drive time computed; Reno-ish check:", np.nanpercentile(drive_h, [5, 50, 95]))

    # ------------------------------------------------ off-trail travel cost
    veg = read_grid(INTERIM / "veg" / "nav_factor.tif") if (INTERIM / "veg" / "nav_factor.tif").exists() else None
    slope = np.nan_to_num(read_grid(INTERIM / "env" / "slope.tif"), nan=0.0)
    if veg is None:
        print("WARNING: no vegetation navigability layer; using 2.0 everywhere")
        veg = np.full((NY, NX), 2.0, np.float32)
    veg = np.nan_to_num(veg, nan=3.0)
    slope_f = 1.0 + (slope / 20.0) ** 2                  # 10deg -> 1.25, 20 -> 2, 30 -> 3.25
    off = veg * slope_f
    on_trail = 1.0 + (slope / 45.0) ** 2                 # graded trails: mild penalty
    hike_cost = np.where(trail | car, on_trail, off).astype(np.float64)
    hike_cost = np.where(land, hike_cost, 1e4)
    starts = np.argwhere(car & land & np.isfinite(drive_h))
    mcp2 = MCP_Geometric(hike_cost, fully_connected=True)
    hike, tb = mcp2.find_costs([tuple(s) for s in starts])
    hike_mi = (hike * RES / 1609.34).astype(np.float32)      # equivalent trail miles
    hike_mi[~land] = np.nan
    write_grid(A / "hike_effort_mi.tif", hike_mi)

    # trailhead (source road cell) for every cell -> drive time to that trailhead
    offsets = np.array(mcp2.offsets)
    flat = np.arange(NY * NX, dtype=np.int64)
    tbf = tb.ravel()
    valid = tbf >= 0
    pred = flat.copy()
    rr_, cc_ = np.divmod(flat[valid], NX)
    # skimage stores the step taken *into* the cell, so predecessor = cell - offset
    pr = rr_ - offsets[tbf[valid], 0].astype(np.int64)
    pc = cc_ - offsets[tbf[valid], 1].astype(np.int64)
    pred[valid] = pr * NX + pc
    src = pointer_jump(pred)
    th_drive = drive_h.ravel()[src].reshape(NY, NX)
    th_drive[~land] = np.nan
    write_grid(A / "drive_hours.tif", th_drive)
    th_r, th_c = np.divmod(src, NX)
    np.save(A / "trailhead_index.npy", src.astype(np.int64))

    # distance to nearest trail or road (off-trail distance) in metres
    d_off = distance_transform_edt(~(trail | car)) * RES
    write_grid(A / "offtrail_m.tif", np.where(land, d_off, np.nan))
    write_grid(A / "dirt_miles.tif", np.where(land, dirt_mi.ravel()[src].reshape(NY, NX), np.nan))
    print("access done")


if __name__ == "__main__":
    main()
