# Rare plant finder

A personal model for finding new populations of showy rare native plants (mariposa lilies,
fritillaries, fawn lilies, lilies, orchids, *Dicentra*, *Lewisia*, and odd things like *Diplacus
pictus* and *Triantha*) within an 8-hour drive of Oakland. It ranks three kinds of site:

| Kind | What it is |
|---|---|
| **New habitat** (predicted) | Ground the habitat model rates as suitable, at least 1.5 km from any precise record of that plant |
| **Rediscovery** | A record from before 1990 with nothing recorded within 1.5 km since 2000, with an estimated chance that the plant is still there |
| **Known** | Recent precise records (one per ~3 km, the 40 easiest to reach per plant), for when you just want to see the plant |

Every site gets:
- the drive time from Oakland to the nearest drivable road, and the miles of dirt road on the way;
- a walking effort, in trail-equivalent miles;
- how far it is off-trail and how hard that ground is to cross (chaparral vs. grassland, slope);
- the land manager and any named park;
- how many plant observations have been posted nearby in its flowering season (how well it has been looked over);
- a predicted flowering window.

## What's not in this repository

Rare-plant locations are sensitive, so the site lists, exports, records and the unencrypted map data are left out.
`.gitignore` ignores everything except an approved list, to keep it that way. Running the pipeline makes them on your
own computer.

## What's in `outputs/` after a run

| File | Use |
|---|---|
| `map/index.html` | The interactive map (the unencrypted original of the online one). Open it through a local web server, see below. Pick one plant to see all its public records shaded by age (black = 2015 or later, white = before 1950) and the squares where iNaturalist hides exact locations; each site lists its nearest record since 2000 and before 2000 |
| `exports/new_sites.kml` | The best 2,000 new-habitat and rediscovery sites, in folders by plant group. **Google My Maps** can import this: mymaps.google.com, then Create a new map, then Import. The map then shows up in the Google Maps phone app under Saved, Maps |
| `exports/search_areas.kml` | Outlines of the suitable ground around each predicted site. Best in CalTopo, Gaia GPS or Google Earth |
| `exports/known_sites.kml` | Recent known populations |
| `exports/sites.gpx` | Waypoints for every new site plus its parking spot, for any GPS app |
| `exports/sites.geojson`, `sites.csv` | Everything, with all the numbers |

To open the map locally, `fetch()` needs a web server:

```bash
cd outputs/map
```

```bash
python3 -m http.server 8000
```

Then browse to http://localhost:8000.

**The online map is password-protected.** `docs/` holds an encrypted copy of the map, which GitHub Pages serves
(repository Settings, Pages, Deploy from a branch, `main`, `/docs`). To make it again after a re-run, or to change the
password:

```bash
python scripts/16_lock_map.py
```

It asks for a password (use four or more random words) and rewrites `docs/`; commit and push that. The same files go
into `dist/rareplant-map-locked.zip` for other hosts. The page, sites, areas, records and photos are encrypted
(AES-256-GCM, key from the password by PBKDF2-SHA256 with 600,000 rounds) and decrypted in the visitor's browser. The
background map images are not encrypted; they only show relief, roads and public land. Things to know:
- Anyone can download the encrypted files, so the password has to be hard to guess.
- Never commit the password.
- A new password protects new versions only. Older versions stay in the git history and still open with the old one.
- It uses the Leaflet copy in `scripts/vendor/leaflet`, not the one from the public CDN.

**Phone apps.**
- **CalTopo** (free tier works) and **Gaia GPS** import KML and GPX and have public-land and topo layers, which is ideal for this.
- **Organic Maps** is free and offline, with good trails. It imports KML and GPX too.
- **Google My Maps** is the way to get the sites into Google Maps.

**Please don't post exact locations of rare plants publicly.** iNaturalist hides them for a reason.

## How it works

1. **Plants** (`01_taxa.py`, `01b_priority.py`).
   - Native taxa in the chosen groups come from iNaturalist, along with their CNPS ranks.
   - Each group has a "looks cool" score (0–5), with per-species overrides; *C. raichei*, *F. pluriflora* and *F. falcata* are favourites.
   - priority = (coolness/5)^1.5 × rarity × 1.5 for favourites. Rarity is 1.0 for CNPS ranks 1–2 and lower for ranks 3–4 or by iNat record count.
   - Taxa with priority ≥ 0.25 are selected, plus single plants named in `SINGLE` (*Dudleya densiflora*): 226 plants,
     204 of them with enough precise records for a habitat model.
2. **Records** (`03_occurrences.py`).
   - iNaturalist research-grade and needs-ID records.
   - Every other GBIF dataset, which includes the California herbaria (CCH).
   - Calflora (`03b_calflora.py`), from files downloaded by hand into `data/raw/calflora/` (its download tool needs
     a free Calflora login): calflora.org/entry/wsearch.html, Native Status = rare, "include iNaturalist records"
     off, "georeferenced records only" on, Column Set = Basic Data plus Management Status, Number of Plants and
     Error Radius (via "customize"), Output Format = CSV. Names are matched to the targets with a few Jepson →
     iNaturalist synonyms; records that repeat a GBIF/iNaturalist one (same plant, same day, within 2 km) are
     dropped, as are "searched for but not found" and "extirpated" records. Location Quality / Error Radius
     become the coordinate uncertainty (low-quality locations are not used for training). Only CNPS-listed plants
     are in that download.
   - Records with hidden (obscured) locations are used only to flag sites "may already be known".
   - A record with no other record of the same plant within 50 km is flagged as a possible misidentification.
     New-habitat sites are only suggested within 50 km of records that have company.
   - Pl@ntNet records in GBIF are dropped (`10_sdm.py occ`, `BAD_DATASETS`): the app's identifications are mostly
     automatic and it doesn't separate garden plants from wild ones, which put Matilija poppy and *Carpenteria*
     in hundreds of gardens and *Dudleya densiflora* in Oceanside.
   - Garden-grown specimens are dropped (`10_sdm.py occ`): botanic gardens, nurseries, "grown from bulbs",
     greenhouse specimens, Carl Purdy's garden, and so on, judged from the locality text.
   - Coordinates that are really a town, county or state centre are treated as imprecise: a point shared
     by 8 or more different plants with no stated uncertainty, or coordinates with one decimal or fewer.
3. **Environment at 250 m** (`02`, `04`, `05`, `05b`):
   - climate: PRISM 1991–2020 normals, plus a summer water deficit;
   - terrain: USGS 3DEP, giving slope, aspect, ruggedness, ridges and hollows, cliffs;
   - soils: UC Davis ISSR-800;
   - geology: USGS state geologic maps, with serpentine/ultramafic flagged and distance to serpentine;
   - vegetation: LANDFIRE 2025.
4. **Access** (`06`, `08`, `09`).
   - **Roads and trails** come from Overture Maps (OpenStreetMap), rasterised. Tracks and roads closed to cars count as trails.
   - **Drive time** is a least-cost path from Oakland at typical speeds, with dirt roads at 30 km/h. It checks out at Sacramento 1.3 h, Reno 3.5 h, Fresno 2.9 h, LA 6.2 h.
   - **Walking effort** is a least-cost path from the nearest drivable road. A flat trail mile counts as 1; off-trail ground is multiplied by vegetation (grass 1.4, woodland 1.6, forest 2, chaparral 8, riparian 4) and by slope.
   - **Land status** comes from BLM's national surface-management map, with park names from Overture/OSM.
5. **Survey effort**.
   - `07_effort.py`: GBIF's count of all plant records per km². It weights the background sample and rewards under-explored places.
   - `07b_local_effort.py` (and `11_candidates.py` for new-habitat candidates, via `src/rpf/local_effort.py`): the number of plant observations (GBIF human observations since 2008, almost all iNaturalist) within 1.5 km of each old record and candidate site, by month. Cached, so re-runs only query new cells.
6. **Habitat models** (`10_sdm.py`).
   - Each taxon gets a MaxEnt model (the `elapid` package) on 40 predictors.
   - The background is target-group: sampled where people record plants, which cancels out roadside bias.
   - Model complexity grows with the number of records.
   - Spatially blocked cross-validation gives an honest AUC, shown on each site.
7. **Sites** (`11_candidates.py`).
   - New-habitat sites need suitability above the 10th percentile of training presences, ≥ 1.5 km from known records, ≤ 8 h drive and ≤ 6 mi walk.
   - Spots are picked by their chance of having the plant (step 8) times ease of access, at least 3 km apart,
     separately in four bands of distance from the nearest known record: 1.5–3, 3–6, 6–12 and over 12 km
     (`BANDS_KM`). The chance is highest close to known populations, so without the bands nearly every spot would
     be just past 1.5 km; with them the map's "From known" slider has far-out spots to show. 18, 12, 12 and 12
     candidates per band.
   - Each candidate's chance is then lowered by how well it has been looked over, using the spotting model described
     under rediscoveries below: plant observations posted within 1.5 km in the plant's flowering season since 2008,
     none of them this plant. The spotting rate is halved, since an undiscovered population is probably small.
     For a mariposa lily, ~50 such observations cut a site's odds to about a tenth; for an orchid, to about a half.
     Hidden iNaturalist records don't soften this (unlike for old records): if many people have looked and the plant
     is there, it has most likely been posted already, hidden or not, so it isn't an undiscovered population.
   - The best 6, 4, 4 and 4 per band are kept (`KEEP_PER_BAND`).
   - In the overall ranking, each further site of the same plant (and kind, and distance band) counts 15% less, so
     the top of the list is varied.
   - Each old record also gets the distance to the nearest record of the plant since 2000, for the same slider.
   - Score = priority × access × chance it's there ÷ 0.6 × 0.8 in a square where iNaturalist hides records of the
     plant. 0.6 is the chance for an untouched old mariposa lily record, so new-habitat sites and old records share
     one scale: old records score priority × access × 0.8 × chance still there ÷ 0.6, known sites a flat
     priority × access × 0.5. The habitat score, distance to known records and search effort all enter through the
     chance. Model reliability and the amount of habitat nearby no longer count: the chance was as well calibrated
     for plants with weak habitat models as for strong ones. (Earlier versions used habitat score × search-effort
     discount × model reliability × habitat nearby, which ranked far-off spots with high habitat scores well even
     though few of them pan out.)
   - Access counts down beyond a 4 h drive, longer walks and land that needs permission.
   - The flowering window comes from a fit of record dates against spring temperature, applied to the site's spring temperature.
   - **Is an old population still there?** Each rediscovery gets a rough chance, from a small model fitted on
     every old record of these plants (about 2,900 usable ones) according to whether it was in fact found again
     within 1.5 km since 2000. Two things count against an old record:
     - plant observations posted within 1.5 km during its flowering season since 2008, none of them of this plant;
     - the share of land within ~1.5 km that is now farmland or built up (LANDFIRE).

     The baseline chance and how easily the plant is spotted are fitted per group. Old mariposa lily, fritillary
     and fawn lily records were found again far more often than old lily and orchid records. Where iNaturalist
     hides the plant's records and has hidden ones in the area, observations count against it only in proportion
     to how often its records are public. 5% of surviving populations are assumed to be where nobody walks, so
     heavy effort never rules a site out completely. Rediscoveries under 10% are "long shots". The model and its
     fit are printed when `11_candidates.py` runs and saved in `data/processed/fate_model.csv`.
   - **Is a new-habitat site likely to have the plant?** Each new-habitat site gets a chance that the plant grows
     within 1.5 km, from `data/processed/presence_model.json` (fitted by `11a_presence_model.py`, below). The map's
     "Chance it's there" slider filters on this and, for old records, on the chance they are still there; the
     "From known" slider on the distance to the nearest known record.
8. **Chance a new-habitat site has the plant** (`09b_state_mask.py`, `11a_presence_model.py`; run before
   `11_candidates.py`). A habitat score is a ranking, not a probability, and the top-ranked spots are partly there
   by fluke (the winner's curse). This turns it into a probability using Calflora records the habitat models had
   not seen, scored with the models saved in `data/baseline_pre_calflora/` (fitted before Calflora was added):
   - For up to 4,000 random cells per plant in its candidate area (California, within the drive and walk limits,
     ≥ 1.5 km from every record we had), the outcome is whether Calflora has a new population of the plant (a
     record ≥ 1.5 km from all of ours) within 1.5 km. 442,000 cells of 127 plants; 5,393 have one.
   - P(record) = ψ × P(Calflora recorded it | it's there). ψ, the chance the plant is there, is a logistic function
     of the habitat score (on the logit scale), the log distance to the nearest known record and the log of the
     plant-record density around (`effort_records_per_km2.tif`), with one intercept per group (mariposa lilies,
     fritillaries, fawn lilies, lilies, orchids, the rest). Calflora's chance of recording a population rises with
     the number of other rare-plant records it has within 1.5 km (`calflora_effort.parquet`, all rare-plant records
     in the download): 13% with none, half-way to certain at about 5. California only (`09b_state_mask.py` makes
     the state outline from Overture Maps).
   - Distance to known records dominates (ψ falls about 2.2-fold for each doubling of distance); the habitat score
     adds a little. Held-out plants (five-fold, leaving out whole plants) are well calibrated up to about 20%;
     above that the model is too hopeful for a new plant.
   - Checked on the 1,445 California sites the pre-Calflora map actually suggested, the model was too hopeful by
     about half (2.6% predicted to have a new Calflora population within 1.5 km, 1.3% did). So on the map the
     odds are multiplied by each site's search factor (the likelihood ratio of nobody having posted the plant
     despite the flowering-season observations around it, which the model otherwise doesn't see) and by a
     winner's-curse factor fitted on those sites: 0.55 (95% interval 0.33–0.88). After that the predicted and
     observed rates agree across the range. Of those sites, half come out under 2%, a tenth over 13%.
   - These are model figures, good to perhaps a factor of two. Outside California they are extrapolated.
9. **Map and exports** (`12_basemap.py`, `13a_photos.py`, `13_exports.py`).
10. **Checking against Calflora** (`15_check_vs_calflora.py`). Before Calflora was added, the model outputs were
    saved in `data/baseline_pre_calflora/` and scored against the Calflora records they had never seen; the
    results are in `outputs/calflora_check.md`. Re-running it after Calflora is part of the training data isn't
    an independent check.

## Caveats

- **Missing data.** Calflora records of CNPS-listed plants are included (downloaded December 2026); Calflora records of
  the unranked plants, Calflora's unpublished records and CNDDB (subscription only) are not. Some "new" sites may
  already be known, so check the Calflora link on each site.
- **Hidden locations.** iNaturalist hides exact locations of many rare taxa (±~20 km). Sites in the same 0.2° cell as a hidden record are flagged and down-weighted.
- **Model limits.** Habitat models predict *suitable conditions*, not plants. Expect most predicted sites to be empty; the good ones are where the model is confident, the area is barely botanised, and the access is easy.
- **Taxonomy.** Taxa with few records (fewer than 6 precise 250 m cells) aren't modelled but still get rediscovery and known sites. Taxonomy follows iNaturalist, so a few varieties may be lumped or split differently from the Jepson eFlora.
- **Land and roads.** Land status misses many private inholdings and doesn't know park rules (many parks ban off-trail travel). Some OSM dirt roads are gated or need high clearance. Check before you go.

## Re-running and tuning

Python 3.11+ and about 15 GB of disk for raw data. A full run takes 3–4 hours, mostly downloads and model fitting.

```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
```

```bash
bash run_all.sh
```

Every download is cached in `data/raw/`, so re-runs skip what is already there.

**Rebuilding from the data zips.** (These are private copies made by `14b_package_data.py`, not published here.) Unzip every `rareplant-data-*.zip` part into this folder (they merge into
`data/`), copy your Calflora download into `data/raw/calflora/` (it isn't in the zips because it lists observers
by name) and run `bash run_all.sh`. Each part is under about 400 MB. The groups:

- `records`: iNaturalist and GBIF records and taxon lists, GBIF effort tiles, nearby-effort counts, photos,
  BLM land status, the California outline, the LANDFIRE vegetation layers already on the grid (the LANDFIRE
  service isn't cached tile by tile, so `05b_vegetation.py` keeps these), park outlines, and the
  pre-Calflora snapshot that `11a_presence_model.py` needs. The record queries are rate-limited and the records
  change over time, so these are the slowest to get again and the ones that make a rebuild match this one.
- `soil`: UC Davis ISSR-800 soil rasters and the USGS state geologic maps for California, Oregon and Nevada.
  These were downloaded by hand, so no script fetches them.
- `roads`: Overture road segments for the study area. Overture removes old releases after a few months; while
  these files are present, `06a_fetch_overture.py` uses them instead of the newest release.
- `climate` and `elevation` (optional): PRISM normals (1.7 GB) and USGS 3DEP tiles (5.3 GB). Without them,
  `run_all.sh` downloads them from PRISM and USGS, which keep these files unchanged.

`python scripts/14b_package_data.py` makes the essential parts again (add `climate elevation` for the rest).
Without any zips, a plain `bash run_all.sh` downloads everything except the soil and geology files, which go in
`data/raw/soil/` and `data/raw/geology/` (see the file names `05_climate_soil_geology.py` reads).

- **`config.yaml`**: the starting point, drive limits, walking limit, the novelty radius (1.5 km) and the rediscovery dates.
- **`data/taxa_overrides.csv`**: your own edits to the plant list. Copy `data/taxa_overrides.example.csv`. Its columns:
  - `name`: the iNat name.
  - `coolness`: 0–5.
  - `favourite`: 1 gives a 1.5× boost.
  - `include`: 1 always models the plant, even if common (peonies, say); 0 never does.

  Then re-run from `01_taxa.py`.
- **Group scores**: edit `CLADES` and `OVERRIDES` at the top of `scripts/01_taxa.py`.
- **Off-trail difficulty by vegetation**: `NAV` in `scripts/05b_vegetation.py`.
- **Road speeds**: `SPEED` in `scripts/08_access.py`.
- **Scoring weights**: `scripts/11_candidates.py`.

To fit just a few plants again after changing something:

```bash
python scripts/10_sdm.py fit "Calochortus raichei" "Fritillaria falcata"
```

Then re-run `11_candidates.py` and `13_exports.py`.

## Data sources and licences

- iNaturalist (records CC0/CC BY/CC BY-NC; photos credited on each plant)
- GBIF and the California Consortium of Herbaria
- Calflora (www.calflora.org), downloaded through its Observation Download tool
- PRISM Climate Group (Oregon State University)
- USGS 3DEP and the USGS state geologic map compilation
- UC Davis California Soil Resource Lab (ISSR-800)
- LANDFIRE
- BLM surface management agency map
- Overture Maps Foundation (OpenStreetMap contributors, ODbL)

Personal, non-commercial use.
