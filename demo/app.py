"""
The demo web app
COMMAND: python demo/app.py
WEBSITE: http://127.0.0.1:5000

Model is loaded once when this file starts, then every upload reuses it.
"""
import base64
import io
import threading
import time

import numpy as np
from flask import Flask, jsonify, request
from PIL import Image
from predictor import Predictor, model_input_preview
from src.geo.metrics import geoscore, haversine_np

# Upload Limits
MAX_UPLOAD_MB = 20
MIN_SIDE_REJECT = 100
MIN_SIDE_WARN = 224
MAX_PIXELS = 100000000
NARROW_WARN = 0.6

app = Flask(__name__)  # Creates static file routes. Static files are served from demo/static/
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

predictor = Predictor() # Loads the model once (slow, ~seconds), then can call .predict(image) as many times (fast)
predictor.predict(Image.new("RGB", (224, 224))) # Practice prediction, so the first real one is fast.
predict_lock = threading.Lock() # Only one prediction at a time (since on gpu)


def error(message, status):
    """Returns an error message as JSON with a status code."""
    return jsonify({"error": message}), status

@app.errorhandler(413)
def too_large(_):
    """Flask way of handling files over the MAX_CONTENT_LENGTH limit."""
    return error(f"That file is too big (the limit is {MAX_UPLOAD_MB} MB).", 413)

@app.get("/")
def index():
    """GET /
    Root; sends the static index.html page (the web app)
    """
    return app.send_static_file("index.html")

@app.get("/api/info")
def info():
    """GET /api/info
    Returns details about the model displayed in the page footer.
    """
    m = predictor.meta["val_metrics"]
    val = {k: float(m[k]) for k in ("geoscore", "median_km", "mean_km") if k in m}
    return jsonify({"checkpoint": predictor.checkpoint_dir.name, "num_cells": predictor.meta["num_cells"],
                    "device": predictor.device.type, "val": val})

def parse_points(body):
    """Return the true location and the guesses as numbers, or None if anything is invalid."""
    try:
        truth = [float(v) for v in body["truth"]]
        points = [[float(v) for v in p] for p in body["points"]]
    except (KeyError, TypeError, ValueError):
        return None

    if not 0 < len(points) <= 50:
        return None
    for p in [truth, *points]:
        if len(p) != 2 or not (abs(p[0]) <= 90 and abs(p[1]) <= 180):
            return None
    return truth, points

@app.post("/api/score") 
def score():
    """POST /api/score
    Returns the distance and GeoScore for each guess compared to the true location.
    - Request JSON:  {"truth": [lat, lon], "points": [[lat, lon], ...]}
    - Response JSON: {"distance_km": [...], "geoscore": [...]}, one entry per point
    """
    body = request.get_json(silent=True) or {}

    # Validate the input: truth (the true location) must be a lat/lon pair, points (the guesses) must be a list of lat/lon pairs, all finite and in range.
    parsed = parse_points(body)
    if parsed is None:
        return error("Enter the location as latitude, longitude (latitude -90 to 90, longitude -180 to 180).", 400)
    truth, points = parsed

    # Compute the distance and GeoScore for each guess
    pts = np.asarray(points)
    dist = haversine_np(pts[:, 0], pts[:, 1], truth[0], truth[1])
    return jsonify({"distance_km": [float(d) for d in dist], "geoscore": [float(s) for s in geoscore(dist)]})

@app.post("/api/predict")
def predict():
    """POST /api/predict
    Checks an uploaded photo, runs the model on it, and returns the guesses.
    """

    # Check if the request has a file part
    f = request.files.get("image")
    if f is None or f.filename == "":
        return error("No file was uploaded.", 400)

    # Check if the file is a valid image and image is not too big
    try:
        img = Image.open(f.stream)
        w, h = img.size
        if w * h > MAX_PIXELS:
            return error(f"That image is too large ({w}x{h} pixels). Please upload a smaller one.", 413)
        img.load()
    except Image.DecompressionBombError:
        return error("That image has too many pixels. Please upload a smaller one.", 413)
    except Exception:
        return error("Couldn't read that file as an image. Try a JPEG or PNG.", 400)

    # Check if the image is too small to be useful
    if min(w, h) < MIN_SIDE_REJECT:
        return error(f"That image is too small ({w}x{h}). The shorter side must be at least " f"{MIN_SIDE_REJECT} pixels.", 422) 

    # Warn if the image is small or narrow, but still try to predict
    warnings = []
    if min(w, h) < MIN_SIDE_WARN:
        warnings.append(f"This image is small ({w}x{h}). It gets enlarged to 224 pixels, "
                        "so the guess is less reliable.")
    kept = min(w, h) / max(w, h)
    if kept < NARROW_WARN:
        warnings.append(f"The model only sees the middle square of the photo (about {kept:.0%} of it).")

    # Run the model on the image (timed)
    t0 = time.perf_counter()
    with predict_lock:
        out = predictor.predict(img)
    elapsed_ms = round(1000 * (time.perf_counter() - t0))

    # Save the model's 224x224 input crop as a base64-encoded PNG for the web page to display
    buf = io.BytesIO()
    model_input_preview(img).save(buf, format="PNG")
    crop = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

    return jsonify({"guess": out["guess"], "top": out["top"], "crop": crop,
                    "size": [w, h], "warnings": warnings, "elapsed_ms": elapsed_ms})

# Run the app on localhost:5000 (only if this file is run directly, not imported)
if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)