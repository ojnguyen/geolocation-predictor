"""Turn the raw OSV-5M download into the smaller dataset we train on.

Steps:
    1. Keep the 50 countries with the most photos in the full training list.
    2. Shrink each photo to 224 pixels on its short side, reading it straight
       from the zip files to avoid unpacking about 16 GB.
    3. Split the training photos about 90/10 into train and validation.
    4. Write train.csv, val.csv and test.csv to data/processed/.

Needs: data/raw/, created by scripts/download.sh
Next: scripts/build_geocells.py adds a cell number to every photo

NOTE: This is safe to run again. Photos that are already resized are skipped.

[COMMANDS]
    python scripts/prepare_data.py
"""
import io
import os
import zipfile
from concurrent.futures import ThreadPoolExecutor
from glob import glob

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from tqdm import tqdm

RAW, OUT = "data/raw", "data/processed"
IMG_OUT = os.path.join(OUT, "images")
TOP_K = 50 # Number of countries to keep
VAL_FRAC = 0.1  # Fraction of training data to use for validation
SIZE = 224  # Shortest side of resized images
QUALITY = 90  # JPEG quality of resized images
MAX_PENDING = 512 # Maximum number of pending futures before waiting for them to finish
SEED = 42
COLS = ["id", "latitude", "longitude", "country", "sequence", "region", "sub-region", "city",
        "unique_country", "unique_region", "unique_sub-region", "unique_city",
        "quadtree_10_1000", "land_cover", "climate", "drive_side", "dist_sea"]


def load_csv(name):
    """Loads one raw CSV, keeping only columns we need (COLS)"""
    return pd.read_csv(os.path.join(RAW, name), usecols=COLS, dtype={"id": str, "sequence": str})


def resize_bytes(data, dst):
    """Shrinks one photo so its shortest side is 224px, then saves to dst."""
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = SIZE / min(w, h)
    im.resize((round(w * s), round(h * s)), Image.BICUBIC).save(dst, quality=QUALITY)


def extract_resized(split, keep_ids):
    """Resizes every photo in a split's zip files whose ID is in keep_ids.

    A split is either "train" or "test". The zip files (after downloaded) are in RAW/images/<split>/*.zip.

    Returns the IDs that were found, so rows without a photo can be dropped.
    """
    os.makedirs(IMG_OUT, exist_ok=True)
    done = set()
    with ThreadPoolExecutor(os.cpu_count() or 8) as ex: # Multithreading
        for z in sorted(glob(os.path.join(RAW, "images", split, "*.zip"))): # Looping through all zip files in the split
            futures = []
            with zipfile.ZipFile(z) as f:
                for name in tqdm(f.namelist(), desc=f"{split}/{os.path.basename(z)}"): # Looping through all files in the zip file
                    if not name.endswith(".jpg"):
                        continue
                    img_id = os.path.splitext(os.path.basename(name))[0]
                    if img_id not in keep_ids: # Skip photos with ids not in keep_ids
                        continue
                    dst = os.path.join(IMG_OUT, f"{img_id}.jpg")
                    if not os.path.exists(dst):
                        futures.append(ex.submit(resize_bytes, f.read(name), dst)) # Submitting the resize task to the thread pool
                        if len(futures) >= MAX_PENDING: # If we have MAX_PENDING futures, wait for them to finish before continuing.
                            for fu in futures:
                                fu.result()
                            futures = []
                    done.add(img_id)
            for fu in futures:
                fu.result()
    return done


def main():
    """Filters countries, resizes photos, splits the data, and writes the CSVs."""
    train = load_csv("train.csv")
    test = load_csv("test.csv")
    top = train["country"].value_counts().head(TOP_K).index # Top TOP_K countries (their IDs) by number of photos.
    train, test = train[train["country"].isin(top)], test[test["country"].isin(top)] # Separating to include only top countries

    # Resizes photos and sets train/test to only include rows whose photos were found and resized.
    train = train[train["id"].isin(extract_resized("train", set(train["id"])))]
    test = test[test["id"].isin(extract_resized("test", set(test["id"])))]

    # Split the training data into train and validation, keeping all photos from the same sequence (drive) together.
    train["sequence"] = train["sequence"].fillna(train["id"])
    gss = GroupShuffleSplit(n_splits=1, test_size=VAL_FRAC, random_state=SEED)
    tr_idx, va_idx = next(gss.split(train, groups=train["sequence"]))
    train.iloc[tr_idx].to_csv(os.path.join(OUT, "train.csv"), index=False)
    train.iloc[va_idx].to_csv(os.path.join(OUT, "val.csv"), index=False)
    test.to_csv(os.path.join(OUT, "test.csv"), index=False)
    print(f"train={len(tr_idx)} val={len(va_idx)} test={len(test)} countries={len(top)}")


if __name__ == "__main__":
    main()
 