"""Fixed image-only streams and evaluator-only annotations for audited BDAPPV."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

import torch

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def tensor_image(image):
    a = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(((a - MEAN) / STD).transpose(2, 0, 1).copy())


def read_mask(path):
    with Image.open(path) as image:
        a = np.array(image)
    if a.ndim == 3:
        if not np.all(a[..., :3] == a[..., :1]):
            raise ValueError(f"Unequal mask color channels: {path}")
        a = a[..., 0]
    return (a > 0).astype(np.uint8)


NATIVE_SIZE = (400, 400)
DOMAIN_COUNTS = {"Google": 28807, "IGN": 17325}


@dataclass(frozen=True)
class Tile:
    image: str
    domain: str
    mask: str | None


def inventory(folder):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    paths = {}
    for path in folder.rglob("*"):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            key = path.stem.casefold()
            if key in paths:
                raise ValueError(f"Duplicate tile {key} in {folder}")
            paths[key] = path
    return paths


def build_stream(root, stream):
    root = Path(root)
    with (root / "metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        metadata = list(csv.DictReader(file))
    tiles = []
    for domain, count in DOMAIN_COUNTS.items():
        folder = root / domain.lower()
        images = inventory(folder / "img")
        masks = inventory(folder / "mask")
        controlled = {
            r["identifiant"].casefold()
            for r in metadata
            if r[domain + "Controlled"].lower() == "true"
        }
        if (
            len(images) != count
            or masks.keys() - images.keys()
            or (controlled & images.keys()) - masks.keys()
        ):
            raise ValueError(f"Inconsistent {domain} inventory or missing controlled annotation")
        expected_masks = 13303 if domain == "Google" else 7685
        if len(masks) != expected_masks:
            raise ValueError(f"Expected {expected_masks} {domain} mask files")
        for key in sorted(images):
            mask = masks[key].relative_to(root).as_posix() if key in masks else None
            tiles.append(Tile(images[key].relative_to(root).as_posix(), domain, mask))
    if stream != "continual_g2i":
        if not stream.startswith("mixed_seed") or not stream[10:].isdigit():
            raise ValueError("Use continual_g2i or mixed_seed followed by an integer")
        order = np.random.default_rng(int(stream[10:])).permutation(len(tiles))
        tiles = [tiles[i] for i in order]
    return tiles


class ImageStream(Dataset):
    """Workers see paths for RGB images only."""

    def __init__(self, root, image_paths):
        self.root = root
        self.image_paths = tuple(image_paths)

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        path = self.root / self.image_paths[index]
        with Image.open(path) as source:
            if source.size != NATIVE_SIZE[::-1]:
                raise ValueError(f"Unexpected image dimensions: {path}")
            image = source.convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
            return tensor_image(image)


def read_annotation(root, tile):
    if tile.mask is None:
        mask = np.zeros(NATIVE_SIZE, dtype=bool)
    else:
        mask = read_mask(root / tile.mask).astype(bool)
    if mask.shape != NATIVE_SIZE:
        raise ValueError(f"Expected a 400 x 400 annotation: {tile.image}")
    return mask
