#!/usr/bin/env bash
# Zip the code, settings and results (not the ~15 GB of raw downloads) into rareplant-finder.zip
# For your own use: this zip has the unencrypted sites in it, so don't publish it.
set -euo pipefail
cd "$(dirname "$0")/.."
rm -f rareplant-finder.zip
zip -qr rareplant-finder.zip .gitignore README.md config.yaml requirements.txt run_all.sh scripts src \
    data/taxa_overrides.example.csv data/processed/taxa.csv data/processed/models.csv \
    data/processed/fate_model.csv data/processed/presence_model.json data/interim/local_effort.csv data/processed/calflora_check_*.csv \
    outputs/sites.csv outputs/exports outputs/map outputs/calflora_check.md \
    -x '*/__pycache__/*' '*.pyc'
ls -la rareplant-finder.zip
