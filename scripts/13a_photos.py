"""Download one iNaturalist default photo per selected taxon and pack them into a sprite sheet
(the map page cannot load remote images). Attribution strings are kept in taxa.csv."""
import io
import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rpf.common import OUT, PROC, RAW, session  # noqa: E402

S = 112          # px per photo in the sprite
COLS = 16
taxa = pd.read_csv(PROC / "taxa.csv")
taxa = taxa[taxa.selected & taxa.photo_url.notna()].reset_index(drop=True)
cache = RAW / "photos"
cache.mkdir(parents=True, exist_ok=True)
sess = session()
rows = (len(taxa) + COLS - 1) // COLS
sheet = Image.new("RGB", (COLS * S, rows * S), (230, 230, 225))
pos = {}
for i, t in taxa.iterrows():
    f = cache / f"{int(t.inat_id)}.jpg"
    if not f.exists():
        url = str(t.photo_url).replace("/medium.", "/small.")
        try:
            r = sess.get(url, timeout=60)
            r.raise_for_status()
            f.write_bytes(r.content)
        except Exception as e:  # noqa: BLE001
            print("photo failed", t["name"], e)
            continue
    im = Image.open(io.BytesIO(f.read_bytes())).convert("RGB")
    w, h = im.size
    m = min(w, h)
    im = im.crop(((w - m) // 2, (h - m) // 2, (w - m) // 2 + m, (h - m) // 2 + m)).resize((S, S), Image.LANCZOS)
    x, y = (i % COLS) * S, (i // COLS) * S
    sheet.paste(im, (x, y))
    pos[t["name"]] = [x, y]
(OUT / "map").mkdir(parents=True, exist_ok=True)
sheet.save(OUT / "map" / "photos.jpg", quality=80, optimize=True)
json.dump(dict(size=S, cols=COLS, w=sheet.width, h=sheet.height, pos=pos), open(OUT / "map" / "photos.json", "w"))
print(len(pos), "photos", (OUT / "map" / "photos.jpg").stat().st_size // 1024, "KB")
