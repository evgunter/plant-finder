"""Make a copy of the map that only opens with a password, for GitHub Pages or any static web host.

    python scripts/16_lock_map.py            # asks for a password
    RPF_PASSWORD='...' python scripts/16_lock_map.py

Reads outputs/map and writes docs/ (which GitHub Pages serves) and the same files in dist/rareplant-map-locked.zip.
The sites, areas, records, photos and the page itself are encrypted (AES-256-GCM, key from the password
by PBKDF2-SHA256); the visitor's browser decrypts them. The background map images (relief, roads, public
land) are copied as they are: they show nothing about plants.
"""
import base64
import getpass
import gzip
import json
import os
import re
import secrets
import shutil
import sys
import unicodedata
import zipfile
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.hashes import SHA256
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "outputs/map", ROOT / "docs"
ZIP = ROOT / "dist/rareplant-map-locked.zip"
HERE = Path(__file__).resolve().parent
ITER = 600_000
MIN_LEN = 14


def password():
    pw = os.environ.get("RPF_PASSWORD")
    if pw is None:
        pw = getpass.getpass("Password for the map: ")
        if getpass.getpass("Again: ") != pw:
            sys.exit("The two didn't match.")
    pw = unicodedata.normalize("NFKC", pw).strip()
    if len(pw) < MIN_LEN:
        sys.exit(f"Use at least {MIN_LEN} characters, e.g. four random words. The encrypted files can be "
                 "downloaded by anyone, so a short password could be guessed by brute force.")
    return pw


def swap(html, pattern, new, n):
    html, k = re.subn(pattern, lambda m: new, html)
    if k != n:
        sys.exit(f"index.html has changed: expected {n} of {pattern!r}, found {k}. Update this script.")
    return html


def main():
    pw = password()
    salt = secrets.token_bytes(16)
    aes = AESGCM(PBKDF2HMAC(SHA256(), 32, salt, ITER).derive(pw.encode()))
    if OUT.exists():
        if not (OUT / "index.html").exists() or "rpf-unlock" not in (OUT / "index.html").read_text():
            sys.exit(f"{OUT} holds something other than a locked map; move it away first.")
        shutil.rmtree(OUT)
    (OUT / "d").mkdir(parents=True)

    def seal(data):
        name, nonce = secrets.token_hex(12) + ".bin", secrets.token_bytes(12)
        (OUT / "d" / name).write_bytes(nonce + aes.encrypt(nonce, gzip.compress(data, 9, mtime=0), name.encode()))
        return name

    shutil.copytree(SRC / "base", OUT / "base")
    files = {}
    for p in sorted(SRC.rglob("*")):
        rel = p.relative_to(SRC).as_posix()
        if p.is_file() and rel != "index.html" and not rel.startswith("base/"):
            files[rel] = seal(p.read_bytes())

    # Leaflet goes inside the encrypted page, so no script from elsewhere runs next to the decrypted data
    html = (SRC / "index.html").read_text()
    lf = HERE / "vendor/leaflet"
    js = re.sub(r"//# sourceMappingURL=.*", "", (lf / "leaflet.js").read_text())
    if "</script" in js.lower():
        sys.exit("leaflet.js can't be inlined")
    html = swap(html, r'<script src="https://cdnjs[^"]*leaflet\.min\.js"></script>', f"<script>{js}</script>", 1)
    html = swap(html, r'<link rel="stylesheet" href="https://cdnjs[^"]*leaflet\.min\.css">',
                f"<style>{(lf / 'leaflet.css').read_text()}</style>", 1)
    html = swap(html, r"url\(photos\.jpg\)", "var(--photos)", 2)
    html = swap(html, r'<meta name="viewport"', '<meta name="robots" content="noindex, nofollow, noarchive">\n'
                '<meta name="referrer" content="same-origin">\n<meta name="viewport"', 1)

    app = seal(json.dumps({"html": html, "files": files}).encode())
    cfg = json.dumps({"salt": base64.b64encode(salt).decode(), "iter": ITER, "app": app})
    (OUT / "index.html").write_text(swap((HERE / "lock_page.html").read_text(), r"/\*CFG\*/null", cfg, 1))
    (OUT / ".nojekyll").touch()      # GitHub Pages: serve the files as they are
    (OUT / "404.html").write_text('<!DOCTYPE html><meta name="robots" content="noindex"><title>Not found</title>Not found.\n')
    (OUT / "robots.txt").write_text("User-agent: *\nDisallow: /\n")
    (OUT / "_headers").write_text("/*\n  X-Robots-Tag: noindex, nofollow\n  Referrer-Policy: same-origin\n"
                                  "  X-Content-Type-Options: nosniff\n  X-Frame-Options: DENY\n")

    ZIP.parent.mkdir(exist_ok=True)
    ZIP.unlink(missing_ok=True)
    out = [p for p in sorted(OUT.rglob("*")) if p.is_file()]
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_STORED) as z:
        for p in out:
            z.write(p, p.relative_to(OUT).as_posix())
    print(f"{len(out)} files, {sum(p.stat().st_size for p in out) / 1e6:.1f} MB, largest "
          f"{max(p.stat().st_size for p in out) / 1e6:.1f} MB -> {OUT.relative_to(ROOT)}, {ZIP.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
