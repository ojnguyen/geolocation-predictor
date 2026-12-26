"""Geocell utilities.

Divides the world into geocells (the areas the model chooses between).

Cells are built from TRAINING PHOTOS ONLY.
Areas with many photos get small cells, and areas with few photos get large ones.
- Starts with a single cell covering the whole world, then recursively splits any cell (into four sub-cells) that has more than <max> training photos.
- Column `cell_q<max>` = quadtree where each cell holds at most <max> train images
- cells with < 10 pictures are merged into a neighbour cell

Used by:
    scripts/build_geocells.py    adds a cell number to every photo
    src/geo/train.py             builds and saves the cell list
    scripts/evaluate.py          loads the saved cell list
    scripts/baselines.py         builds the cell list for the simple strategies
"""
import json
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


def _nearest_cell(cent, lat, lon):
    """Returns the closest cell center for each point (lat, lon)."""
    tree = BallTree(np.radians(cent[["lat", "lon"]].to_numpy()), metric="haversine")
    _, nn = tree.query(np.radians(np.c_[lat, lon]), k=1)
    return cent.index.to_numpy()[nn[:, 0]]


def build_quadtree(train_lat, train_lon, query_lat, query_lon, max_per_cell, min_per_cell=10,
                   max_depth=14):
    """Assigns every photo to a cell by splitting the map into smaller boxes.

    1. Split any box with more than max_per_cell training photos into four.
       Boxes with no training photos are ignored (doesn't get a number).
    2. If a cell has fewer than min_per_cell training photos, drop it and move its
       photos to the cell with the nearest center.
    3. Renumber the cells from 0 with no gaps.

    "Train" photos decide where the cells go.
    "Query" photos (validation and test) are only placed into them. This is the "right answer" for the model to learn.
    
    Returns the cell numbers for both groups.
    """
    t_cells = np.full(len(train_lat), -1, dtype=np.int64)
    q_cells = np.full(len(query_lat), -1, dtype=np.int64)
    next_id = 0

    def split_box(train_idx, query_idx, lat0, lat1, lon0, lon1, depth):
        """Splits this box into four if it is too full. Otherwise, numbers it."""
        nonlocal next_id
        if len(train_idx) > max_per_cell and depth < max_depth:
            mid_lat, mid_lon = (lat0 + lat1) / 2, (lon0 + lon1) / 2
            tn, te = train_lat[train_idx] >= mid_lat, train_lon[train_idx] >= mid_lon
            qn, qe = query_lat[query_idx] >= mid_lat, query_lon[query_idx] >= mid_lon
            for n, e, box in ((False, False, (lat0, mid_lat, lon0, mid_lon)), (False, True, (lat0, mid_lat, mid_lon, lon1)),
                              (True, False, (mid_lat, lat1, lon0, mid_lon)), (True, True, (mid_lat, lat1, mid_lon, lon1))):
                split_box(train_idx[(tn == n) & (te == e)], query_idx[(qn == n) & (qe == e)], *box, depth + 1)
        elif len(train_idx) > 0:
            t_cells[train_idx] = q_cells[query_idx] = next_id
            next_id += 1

    # Starts with a single box covering the whole world, and split it recursively
    split_box(np.arange(len(train_lat)), np.arange(len(query_lat)), -90.0, 90.01, -180.0, 180.01, 0)

    # If a cell has fewer than min_per_cell training photos, drop it and move its photos to the cell with the nearest center.
    g = pd.DataFrame({"c": t_cells, "lat": train_lat, "lon": train_lon}).groupby("c")
    cent, counts = g.mean(), g.size()
    big = cent[counts >= min_per_cell]

    small_t = ~np.isin(t_cells, big.index)
    if small_t.any():
        t_cells[small_t] = _nearest_cell(big, train_lat[small_t], train_lon[small_t])
    orphan_q = ~np.isin(q_cells, big.index)
    if orphan_q.any():
        q_cells[orphan_q] = _nearest_cell(big, query_lat[orphan_q], query_lon[orphan_q])

    # Renumber the cells from 0 with no gaps
    remap = {c: i for i, c in enumerate(sorted(big.index))}
    return np.vectorize(remap.get)(t_cells), np.vectorize(remap.get)(q_cells)


def build_cell_index(train_df: pd.DataFrame, cell_column: str):
    """Returns each cell's number for the model (0-based, no gaps), and its center point (from its training photos).

    The center is the average location of the cell's training photos.
    """
    cells = sorted(train_df[cell_column].unique().tolist())
    cell_to_idx = {c: i for i, c in enumerate(cells)}
    cent = train_df.groupby(cell_column)[["latitude", "longitude"]].mean().loc[cells]
    centroids = cent.to_numpy(dtype=np.float32)  # [num_cells, 2] (lat, lon)
    return cell_to_idx, centroids


def save_cell_index(path, cell_to_idx, centroids):
    """Saves the cell numbers and centers to cells.json."""
    with open(path, "w") as f:
        json.dump({"cells": {str(k): v for k, v in cell_to_idx.items()},
                   "centroids": centroids.tolist()}, f)


def load_cell_index(path):
    """Loads the cell numbers and centers from cells.json."""
    with open(path) as f:
        d = json.load(f)
    return d["cells"], np.asarray(d["centroids"], dtype=np.float32)
