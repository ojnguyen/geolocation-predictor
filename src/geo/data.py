"""Loads and prepares photos for the model.

Used by:
    src/geo/train.py       loads training and validation photos
    scripts/evaluate.py    loads test photos
    demo/predictor.py      prepares uploaded photos the same way as evaluation
"""
import os
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_transforms(train: bool):
    """Return the steps that turn a photo into model input.

    FOR TRAINING:
    - Randomly crop the photo to 224x224 pixels
    - Randomly flip the photo horizontally
    - Randomly change the brightness, contrast, saturation and hue
    FOR EVAL:
    - [FIXED] Resize the photo so its shortest side is 224 pixels
    - [FIXED] Crop the center 224x224 pixels
    """
    if train:
        return T.Compose([
            T.RandomResizedCrop(224, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),  # NOTE: Also flips the driving side and any text, might hurt 
            T.ColorJitter(0.2, 0.2, 0.2, 0.02),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return T.Compose([
        T.Resize(224), T.CenterCrop(224),
        T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class OSVDataset(Dataset):
    """The photos in one CSV (e.g., train.csv), in the form PyTorch needs to load them in batches"""
    def __init__(self, csv_path, image_dir, cell_column, cell_to_idx, train=False):
        """Read the CSV and store each photo's ID, cell label and coordinates."""
        df = pd.read_csv(csv_path, dtype={"id": str})
        self.ids = df["id"].tolist()
        self.labels = [cell_to_idx.get(str(c), -1) for c in df[cell_column]] # geocells' string IDs to integer labels, -1 if not found
        self.coords = torch.tensor(df[["latitude", "longitude"]].to_numpy(), dtype=torch.float32)
        self.image_dir = image_dir
        self.tf = get_transforms(train)

    def __len__(self):
        """Returns the number of photos."""
        return len(self.ids)

    def __getitem__(self, i):
        """Loads and returns one photo, its label and its coordinates."""
        img = Image.open(os.path.join(self.image_dir, f"{self.ids[i]}.jpg")).convert("RGB")
        return self.tf(img), self.labels[i], self.coords[i]
