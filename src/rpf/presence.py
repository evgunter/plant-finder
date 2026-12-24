"""Chance that a plant grows within 1.5 km of a new-habitat site.

The model is fitted by scripts/11a_presence_model.py (data/processed/presence_model.json):

    odds = exp(a[group] + b . features + shift) x search_factor

features: logit(habitat score), log(km to the nearest known record), log(1 + plant records per km2).
search_factor is the site's "nobody posted it despite looking" likelihood ratio (11_candidates.py) and
shift the winner's-curse correction fitted on the sites an earlier map actually suggested.
"""
import json

import numpy as np

from .common import PROC

GROUPS = ["Calochortus", "Fritillaria", "Erythronium", "Lilium", "Orchidaceae", "other"]
PATH = PROC / "presence_model.json"


def group_index(clade):
    return GROUPS.index(clade) if clade in GROUPS else len(GROUPS) - 1


def features(suit, dk_m, eff_km2):
    s = np.clip(np.asarray(suit, float), 0.004, 0.996)
    return np.c_[np.log(s / (1 - s)), np.log(np.clip(np.asarray(dk_m, float) / 1000, 1.5, 150)),
                 np.log1p(np.asarray(eff_km2, float))]


def load():
    return json.loads(PATH.read_text()) if PATH.exists() else None


def chance(M, suit, dk_m, eff_km2, grp, search_factor=1.0):
    z = np.asarray(M["a"])[np.asarray(grp, int)] + features(suit, dk_m, eff_km2) @ np.asarray(M["b"]) + M["shift"] \
        + np.log(np.clip(np.nan_to_num(np.asarray(search_factor, float), nan=1.0), 1e-3, 1))
    return 1 / (1 + np.exp(-z))
