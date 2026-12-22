"""Loads the PNG folders made by data_gen.py. One sample = one area = 6 dates."""
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset

DATA = Path("data")
DATES = 6
MEAN, STD = 0.5, 0.25


def load_arrays(images_dir, masks_dir=None):
    """Returns area ids, images (N,6,H,W,3) uint8 and masks (N,6,H,W) uint8 (or None)."""
    images_dir = Path(images_dir)
    ids = sorted({p.stem.split("_")[0] for p in images_dir.glob("*.png")})
    if not ids:
        raise FileNotFoundError(f"No PNG files in {images_dir}. Run data_gen.py first.")
    h, w = np.asarray(Image.open(images_dir / f"{ids[0]}_1.png")).shape[:2]
    images = np.zeros((len(ids), DATES, h, w, 3), np.uint8)
    masks = None if masks_dir is None else np.zeros((len(ids), DATES, h, w), np.uint8)
    for i, area in enumerate(ids):
        for t in range(DATES):
            name = f"{area}_{t + 1}.png"
            images[i, t] = np.asarray(Image.open(images_dir / name).convert("RGB"))
            if masks is not None:
                masks[i, t] = np.asarray(Image.open(Path(masks_dir) / name).convert("L")) > 127
    return ids, images, masks


class SequenceDataset(Dataset):
    def __init__(self, images, masks, augment=False):
        self.images, self.masks, self.augment = images, masks, augment

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        x = torch.from_numpy(self.images[i]).permute(0, 3, 1, 2).float() / 255 # (T,3,H,W)
        y = torch.from_numpy(self.masks[i]).float().unsqueeze(1) # (T,1,H,W)
        if self.augment:
            k = int(torch.randint(0, 4, (1,)))
            x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            x = (x * float(torch.empty(1).uniform_(0.9, 1.1))).clamp(0, 1)
        return (x - MEAN) / STD, y


def get_loaders(batch_size=4, val_areas=50, num_workers=0):
    """Train and validation loaders. Validation areas are split off from train by area."""
    _, images, masks = load_arrays(DATA / "train" / "images", DATA / "train" / "masks")
    n_train = len(images) - val_areas
    train = Subset(SequenceDataset(images, masks, augment=True), range(n_train))
    val = Subset(SequenceDataset(images, masks), range(n_train, len(images)))
    return (DataLoader(train, batch_size, shuffle=True, num_workers=num_workers),
            DataLoader(val, batch_size, num_workers=num_workers))


def get_test_set(name):
    """name is test_A or test_B. Masks come from data/truth and are used only for scoring."""
    ids, images, masks = load_arrays(DATA / name / "images", DATA / "truth" / name / "masks")
    return ids, SequenceDataset(images, masks)