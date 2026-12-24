#!/usr/bin/env bash
# Full pipeline. Every download is cached in data/raw/, so re-runs are much faster.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs
run() { echo "== $*"; python "$@"; }
run scripts/01_taxa.py
run scripts/01b_priority.py
run scripts/02_download_dem.py
run scripts/03_occurrences.py both
run scripts/03b_calflora.py      # needs the hand-downloaded files in data/raw/calflora/ (see README)
bash scripts/04a_download_prism.sh
run scripts/04_terrain.py
run scripts/05_climate_soil_geology.py
run scripts/05b_vegetation.py
run scripts/06a_fetch_overture.py
run scripts/06_roads.py
run scripts/07_effort.py
run scripts/09_landstatus.py all
run scripts/09b_state_mask.py
run scripts/08_access.py
run scripts/10_sdm.py stack
run scripts/10_sdm.py occ
run scripts/07b_local_effort.py
run scripts/10_sdm.py fit
run scripts/11a_presence_model.py   # needs data/baseline_pre_calflora/ (not in the zip); else keeps presence_model.json
run scripts/11_candidates.py
run scripts/12_basemap.py
run scripts/13a_photos.py
run scripts/13_exports.py
echo "done: open outputs/map/index.html through a local web server (see README)"
