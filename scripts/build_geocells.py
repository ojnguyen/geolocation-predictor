"""Add a geocell number to every photo in train.csv, val.csv and test.csv.

Builds three versions of the map, with at most 2,500, 500 or 100 training photos
per cell, and saves them as the columns cell_q2500, cell_q500 and cell_q100.

Needs: data/processed/, created by scripts/prepare_data.py
Next: src/geo/train.py learns to predict these cells

[COMMANDS]
    python scripts/build_geocells.py
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.geo.geocells import build_quadtree  # noqa: E402

OUT = "data/processed"
MAX_PER_CELL = (2500, 500, 100)  # coarse / medium / fine
MIN_PER_CELL = 10


def main():
    """Builds each version of the cells and writes them back to the CSVs."""
    dfs = {s: pd.read_csv(os.path.join(OUT, f"{s}.csv"), dtype={"id": str, "sequence": str})
           for s in ("train", "val", "test")} 
    train = dfs["train"]
    query = pd.concat([dfs["val"], dfs["test"]])
    n_val = len(dfs["val"])
    for max_per_cell in MAX_PER_CELL:
        col = f"cell_q{max_per_cell}"
        train_cells, query_cells = build_quadtree(train.latitude.to_numpy(), train.longitude.to_numpy(),
                              query.latitude.to_numpy(), query.longitude.to_numpy(), max_per_cell, MIN_PER_CELL)
        dfs["train"][col], dfs["val"][col], dfs["test"][col] = train_cells, query_cells[:n_val], query_cells[n_val:]
        cell_sizes = np.bincount(train_cells)
        print(f"{col}: {len(cell_sizes)} cells, train imgs/cell median={int(np.median(cell_sizes))} min={cell_sizes.min()} max={cell_sizes.max()}")
    for s, df in dfs.items():
        df.to_csv(os.path.join(OUT, f"{s}.csv"), index=False)


if __name__ == "__main__":
    main()
