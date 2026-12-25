"""Distance and accuracy metrics
Answers "how far was each guess from the true location?"

Used by:
    src/geo/losses.py      penalizes far-away guesses during training
    src/geo/train.py       scores the model after every epoch
    scripts/evaluate.py    calculates the final test scores
    scripts/baselines.py   scores the baseline strategies
    demo/                  scores a guess against a location the user enters
"""
import numpy as np
import torch

MAX_GEOSCORE = 5000
GEOSCORE_SCALE_KM = 1492.7
EARTH_RADIUS_KM = 6371.0
THRESHOLDS_KM = (1, 25, 200, 750, 2500)


def haversine_torch(lat1, lon1, lat2, lon2):
    """[PYTORCH] Returns the distance in km between two points on Earth.
    
    Used in the loss due to gradient-calculating abilities.
    """
    lat1, lon1, lat2, lon2 = map(torch.deg2rad, (lat1, lon1, lat2, lon2))
    a = (
        torch.sin((lat2 - lat1) / 2) ** 2
        + torch.cos(lat1) * torch.cos(lat2) * torch.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * torch.asin(torch.sqrt(a.clamp(0, 1)))


def haversine_np(lat1, lon1, lat2, lon2):
    """[NUMPY] Returns the distance in km between two points on Earth.
    
    Used everywhere outside of training.
    """
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def geoscore(dist_km):
    """Converts a distance error to an OSV-5M-style GeoScore (like Geoguessr)."""
    return MAX_GEOSCORE * np.exp(-np.asarray(dist_km, dtype=float) / GEOSCORE_SCALE_KM)


def summarize(dist_km):
    """Returns the project's primary distance errors as a dict."""
    d = np.asarray(dist_km, dtype=float).reshape(-1)
    if d.size == 0:
        raise ValueError("Cannot summarize an empty distance array")
    out = {
        "n": int(d.size),
        "median_km": float(np.median(d)),
        "mean_km": float(d.mean()),
        "geoscore": float(np.mean(geoscore(d))),
    }
    for t in THRESHOLDS_KM:
        out[f"acc@{t}km"] = float(np.mean(d <= t))
    return out


def classification_accuracy(true_values, pred_values):
    """Returns the accuracy of predicted values against true values (returns a value 0 to 1)"""
    true_values = np.asarray(true_values, dtype=object)
    pred_values = np.asarray(pred_values, dtype=object)
    valid = np.array([not _missing(x) and not _missing(y)
                      for x, y in zip(true_values, pred_values)])
    if not valid.any():
        return float("nan")
    return float(np.mean(true_values[valid] == pred_values[valid]))


def _missing(value):
    """Returns True if a value is None, NaN or blank text."""
    if value is None:
        return True
    try:
        return bool(np.isnan(value))
    except (TypeError, ValueError):
        return str(value).strip() == ""

