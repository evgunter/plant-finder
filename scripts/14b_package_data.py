"""Zip the downloaded data so a rebuild needs no network.

Unzip every part into the project folder (they merge into data/), copy your own Calflora download into
data/raw/calflora/ and run `bash run_all.sh`. Each part is an ordinary zip under 395 MB (to fit
upload limits; a file bigger than that gets a part of its own). Already-compressed files (tif, zip, parquet, jpg, mvt) are stored as they are.

    python scripts/14b_package_data.py                  # the essential groups
    python scripts/14b_package_data.py climate elevation   # PRISM and 3DEP too (quick public downloads)

Groups:
  records    iNaturalist / GBIF records and taxon lists, effort tiles and counts, photos, BLM land status,
             California outline, the LANDFIRE layers on the grid (not cached by 05b), park outlines,
             and the pre-Calflora snapshot used by 11a_presence_model.py
  soil       UC Davis ISSR-800 soils and USGS state geologic maps (downloaded by hand)
  roads      Overture road segments for the study area (old Overture releases are deleted)
  climate    PRISM 1991-2020 normals (data/raw/prism, 1.7 GB)
  elevation  USGS 3DEP 1 arc-second tiles (data/raw/dem, 5.3 GB)
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 395e6
STORED = {".tif", ".zip", ".parquet", ".jpg", ".mvt"}
GROUPS = {
    "records": ["data/raw/occ", "data/raw/inat_taxa", "data/raw/gbif_tiles", "data/raw/photos", "data/raw/sma",
                "data/raw/landfire", "data/raw/overture_divisions", "data/raw/local_effort", "data/interim/veg",
                "data/interim/env/veg_*.tif", "data/interim/protected.parquet", "data/baseline_pre_calflora"],
    "soil": ["data/raw/soil", "data/raw/geology"],
    "roads": ["data/raw/overture"],
    "climate": ["data/raw/prism"],
    "elevation": ["data/raw/dem"],
}
ESSENTIAL = ["records", "soil", "roads"]


def files_of(patterns):
    out = []
    for p in patterns:
        for q in sorted(ROOT.glob(p)):
            out += sorted(f for f in q.rglob("*") if f.is_file()) if q.is_dir() else [q]
    return [f for f in out if not f.name.endswith(".part")]


def main(groups):
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    for g in groups:
        bins, room = [], []           # first fit, largest files first
        for f in sorted(files_of(GROUPS[g]), key=lambda f: -f.stat().st_size):
            s = f.stat().st_size
            k = next((i for i, r in enumerate(room) if r >= s), None)
            if k is None:
                bins.append([])
                room.append(LIMIT)
                k = len(bins) - 1
            bins[k].append(f)
            room[k] -= s
        bins = [sorted(b) for b in bins]
        for k, b in enumerate(bins, 1):
            name = dist / f"rareplant-data-{g}-{k}of{len(bins)}.zip"
            with zipfile.ZipFile(name, "w", allowZip64=True) as z:
                for f in b:
                    z.write(f, f.relative_to(ROOT),
                            zipfile.ZIP_STORED if f.suffix.lower() in STORED else zipfile.ZIP_DEFLATED)
            print(f"{name.name}: {len(b)} files, {name.stat().st_size / 1e6:.0f} MB", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:] or ESSENTIAL
    bad = [a for a in args if a not in GROUPS]
    if bad:
        sys.exit(f"unknown group(s) {bad}; choose from {list(GROUPS)}")
    main(args)
