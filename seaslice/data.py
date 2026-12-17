"""
Datasets for SeaSlice training and evaluation on D:\\DataSet\\UnderWaterDataset.
"""
import os
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import torchvision.transforms as T

DATASET_ROOT = os.environ.get("SEASLICE_DATASET_ROOT", r"D:\DataSet\UnderWaterDataset")

PAIRED_SPLITS: Dict[str, Dict[str, Tuple[str, str]]] = {
    "uieb": {
        "train": (os.path.join(DATASET_ROOT, "UIEB", "train", "input"), os.path.join(DATASET_ROOT, "UIEB", "train", "GT")),
        "val": (os.path.join(DATASET_ROOT, "UIEB", "val", "input"), os.path.join(DATASET_ROOT, "UIEB", "val", "GT")),
        "test": (os.path.join(DATASET_ROOT, "UIEB", "test", "input"), os.path.join(DATASET_ROOT, "UIEB", "test", "GT")),
    },
    "lsui": {
        "train": (os.path.join(DATASET_ROOT, "LSUI", "train", "input"), os.path.join(DATASET_ROOT, "LSUI", "train", "GT")),
        "val": (os.path.join(DATASET_ROOT, "LSUI", "val", "input"), os.path.join(DATASET_ROOT, "LSUI", "val", "GT")),
        "test": (os.path.join(DATASET_ROOT, "LSUI", "test", "input"), os.path.join(DATASET_ROOT, "LSUI", "test", "GT")),
    },
    "euvp_d": {
        "train": (os.path.join(DATASET_ROOT, "EUVP-d", "train", "input"), os.path.join(DATASET_ROOT, "EUVP-d", "train", "GT")),
        "val": (os.path.join(DATASET_ROOT, "EUVP-d", "val", "input"), os.path.join(DATASET_ROOT, "EUVP-d", "val", "GT")),
        "test": (os.path.join(DATASET_ROOT, "EUVP-d", "test", "input"), os.path.join(DATASET_ROOT, "EUVP-d", "test", "GT")),
    },
    "euvp_s": {
        "train": (os.path.join(DATASET_ROOT, "EUVP-s", "train", "input"), os.path.join(DATASET_ROOT, "EUVP-s", "train", "GT")),
        "val": (os.path.join(DATASET_ROOT, "EUVP-s", "val", "input"), os.path.join(DATASET_ROOT, "EUVP-s", "val", "GT")),
        "test": (os.path.join(DATASET_ROOT, "EUVP-s", "test", "input"), os.path.join(DATASET_ROOT, "EUVP-s", "test", "GT")),
    },
    "ufo": {
        "train": (os.path.join(DATASET_ROOT, "UFO", "train", "input"), os.path.join(DATASET_ROOT, "UFO", "train", "GT")),
        "val": (os.path.join(DATASET_ROOT, "UFO", "val", "input"), os.path.join(DATASET_ROOT, "UFO", "val", "GT")),
        "test": (os.path.join(DATASET_ROOT, "UFO", "test", "input"), os.path.join(DATASET_ROOT, "UFO", "test", "GT")),
    },
}

UNPAIRED_SPLITS: Dict[str, str] = {
    "u45": os.path.join(DATASET_ROOT, "U45", "test"),
    "ch60": os.path.join(DATASET_ROOT, "CH60", "test"),
    "euvp_unpaired": os.path.join(DATASET_ROOT, "EUVP", "test"),
}

IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def _list_images(folder: str) -> List[str]:
    return sorted(f for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS))


def _match_pairs(inp_dir: str, gt_dir: str) -> List[Tuple[str, str, str]]:
    inp_files = _list_images(inp_dir)
    gt_files = _list_images(gt_dir)
    gt_exact = {f: f for f in gt_files}
    gt_stem = {os.path.splitext(f)[0]: f for f in gt_files}

    pairs = []
    for f in inp_files:
        if f in gt_exact:
            pairs.append((os.path.join(inp_dir, f), os.path.join(gt_dir, gt_exact[f]), f))
        else:
            stem = os.path.splitext(f)[0]
            if stem in gt_stem:
                pairs.append((os.path.join(inp_dir, f), os.path.join(gt_dir, gt_stem[stem]), f))
    if not pairs:
        raise RuntimeError(f"No matched image pairs found between {inp_dir} and {gt_dir}")
    return pairs


def _read_rgb_np(path: str) -> np.ndarray:
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        return np.array(Image.open(path).convert("RGB"))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _fast_rrc_hflip(inp_np: np.ndarray, gt_np: np.ndarray, size: int, scale=(0.80, 1.0), ratio=(0.90, 1.10)):
    """Fast OpenCV uint8 RandomResizedCrop + random horizontal flip (4x faster than float32 TF.resized_crop)."""
    h, w = inp_np.shape[:2]
    area = h * w
    top, left, ch, cw = 0, 0, h, w
    found = False
    for _ in range(10):
        target_area = area * float(np.random.uniform(scale[0], scale[1]))
        aspect = float(np.exp(np.random.uniform(np.log(ratio[0]), np.log(ratio[1]))))
        nw = int(round(np.sqrt(target_area * aspect)))
        nh = int(round(np.sqrt(target_area / aspect)))
        if 0 < nw <= w and 0 < nh <= h:
            top = int(np.random.randint(0, h - nh + 1))
            left = int(np.random.randint(0, w - nw + 1))
            ch, cw = nh, nw
            found = True
            break
    if not found:
        in_ratio = w / max(1, h)
        if in_ratio < ratio[0]:
            cw = w
            ch = int(round(w / ratio[0]))
        elif in_ratio > ratio[1]:
            ch = h
            cw = int(round(h * ratio[1]))
        else:
            cw, ch = w, h
        top = (h - ch) // 2
        left = (w - cw) // 2

    ic = inp_np[top : top + ch, left : left + cw]
    gc = gt_np[top : top + ch, left : left + cw]
    if (ch, cw) != (size, size):
        interp = cv2.INTER_AREA if min(ch, cw) >= size else cv2.INTER_CUBIC
        ic = cv2.resize(ic, (size, size), interpolation=interp)
        gc = cv2.resize(gc, (size, size), interpolation=interp)
    if np.random.random() < 0.5:
        ic = np.ascontiguousarray(ic[:, ::-1])
        gc = np.ascontiguousarray(gc[:, ::-1])
    return ic, gc


def _resize_to_square(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[:2] == (size, size):
        return img
    interp = cv2.INTER_AREA if min(img.shape[:2]) >= size else cv2.INTER_CUBIC
    return cv2.resize(img, (size, size), interpolation=interp)


class PairedDataset(Dataset):
    """
    Paired UIE dataset.
    When preserve_sharp=False (tiny model fast mode): caches (cache_size, cache_size) in RAM.
    When preserve_sharp=True  (SeaSlice-Pro mode): resizes input & GT independently to (size, size)
    and applies exact D4 geometric augmentation (avoiding UFO double-resampling).
    """

    def __init__(
        self,
        inp_dir: str,
        gt_dir: str,
        train: bool = True,
        size: int = 256,
        cache_in_ram: bool = True,
        cache_size: int = 320,
        preserve_sharp: bool = False,
        eval_size: int = 0,
        gpu_aug: bool = False,
        aug_size: int = 0,
        return_u8: bool = False,
    ):
        self.pairs = _match_pairs(inp_dir, gt_dir)
        self.train = train
        self.size = size
        self.cache_in_ram = cache_in_ram
        self.preserve_sharp = preserve_sharp
        self.eval_size = eval_size
        self.gpu_aug = gpu_aug
        self.aug_size = aug_size if aug_size > 0 else size
        self.return_u8 = return_u8
        self.cache_size = 288 if (len(self.pairs) > 2500 and cache_size > 288) else cache_size
        self._cache = None

        if cache_in_ram:
            self._cache = []
            for inp_path, gt_path, name in self.pairs:
                inp = _read_rgb_np(inp_path)
                gt = _read_rgb_np(gt_path)
                if train:
                    if gpu_aug:
                        target = self.aug_size
                        inp = _resize_to_square(inp, target)
                        gt = _resize_to_square(gt, target)
                    elif preserve_sharp:
                        target = 288 if min(inp.shape[:2]) >= 288 else self.size
                        inp = _resize_to_square(inp, target)
                        gt = _resize_to_square(gt, target)
                    else:
                        if gt.shape[:2] != inp.shape[:2]:
                            gt = cv2.resize(gt, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_CUBIC)
                        inp = _resize_to_square(inp, self.cache_size)
                        gt = _resize_to_square(gt, self.cache_size)
                else:
                    if eval_size > 0:
                        inp = _resize_to_square(inp, eval_size)
                        gt = _resize_to_square(gt, eval_size)
                    elif gt.shape[:2] != inp.shape[:2]:
                        gt = cv2.resize(gt, (inp.shape[1], inp.shape[0]), interpolation=cv2.INTER_CUBIC)
                self._cache.append((inp, gt, name))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        if self._cache is not None:
            inp_np, gt_np, name = self._cache[idx]
        else:
            inp_path, gt_path, name = self.pairs[idx]
            inp_np = _read_rgb_np(inp_path)
            gt_np = _read_rgb_np(gt_path)
            if self.train and self.gpu_aug:
                target = self.aug_size
                inp_np = _resize_to_square(inp_np, target)
                gt_np = _resize_to_square(gt_np, target)
            elif self.train and self.preserve_sharp:
                target = 288 if min(inp_np.shape[:2]) >= 288 else self.size
                inp_np = _resize_to_square(inp_np, target)
                gt_np = _resize_to_square(gt_np, target)
            elif (not self.train) and self.eval_size > 0:
                inp_np = _resize_to_square(inp_np, self.eval_size)
                gt_np = _resize_to_square(gt_np, self.eval_size)
            elif gt_np.shape[:2] != inp_np.shape[:2]:
                gt_np = cv2.resize(gt_np, (inp_np.shape[1], inp_np.shape[0]), interpolation=cv2.INTER_CUBIC)

        if self.train and not self.gpu_aug:
            if self.preserve_sharp:
                if inp_np.shape[0] > self.size:
                    crop_p = 0.50 if len(self.pairs) < 1500 else 0.25
                    if np.random.random() < crop_p:
                        inp_np, gt_np = _fast_rrc_hflip(inp_np, gt_np, self.size, scale=(0.85, 1.0), ratio=(0.95, 1.05))
                    else:
                        inp_np = _resize_to_square(inp_np, self.size)
                        gt_np = _resize_to_square(gt_np, self.size)
                # D4 geometric augmentation (8 authentic orientations, zero color distortion)
                k = int(np.random.randint(0, 4))
                if k:
                    inp_np = np.rot90(inp_np, k)
                    gt_np = np.rot90(gt_np, k)
                if np.random.random() < 0.5:
                    inp_np = inp_np[:, ::-1]
                    gt_np = gt_np[:, ::-1]
                inp_np = np.ascontiguousarray(inp_np)
                gt_np = np.ascontiguousarray(gt_np)
            else:
                inp_np, gt_np = _fast_rrc_hflip(inp_np, gt_np, self.size, scale=(0.75, 1.0))

        inp_t = torch.from_numpy(inp_np).permute(2, 0, 1)
        gt_t = torch.from_numpy(gt_np).permute(2, 0, 1)
        if not self.return_u8:
            inp_t = inp_t.float().div_(255.0)
            gt_t = gt_t.float().div_(255.0)
        return inp_t, gt_t, name


class MultiPairedDataset(Dataset):
    """
    Domain-balanced joint dataset across multiple PAIRED_SPLITS (e.g. all 5 datasets).
    Uses ONLY split='train' for training and split='val' for validation (zero test leakage).
    """

    def __init__(
        self,
        keys: Tuple[str, ...] = ("uieb", "lsui", "ufo", "euvp_s", "euvp_d"),
        train: bool = True,
        size: int = 256,
        eval_size: int = 256,
        gpu_aug: bool = True,
        aug_size: int = 288,
        return_u8: bool = True,
        samples_per_domain: int = 1200,
    ):
        self.keys = tuple(keys)
        self.train = train
        self.size = size
        self.eval_size = eval_size if eval_size > 0 else size
        self.gpu_aug = gpu_aug
        self.aug_size = aug_size if aug_size > 0 else size
        self.return_u8 = return_u8
        self.samples_per_domain = samples_per_domain

        split = "train" if train else "val"
        target = self.aug_size if (train and gpu_aug) else (self.size if train else self.eval_size)
        self.domain_caches: List[Tuple[str, List[Tuple[np.ndarray, np.ndarray, str]]]] = []
        self.val_flat: List[Tuple[np.ndarray, np.ndarray, str]] = []

        for k in self.keys:
            inp_dir, gt_dir = PAIRED_SPLITS[k][split]
            pairs = _match_pairs(inp_dir, gt_dir)
            items = []
            for inp_path, gt_path, name in pairs:
                inp = _resize_to_square(_read_rgb_np(inp_path), target)
                gt = _resize_to_square(_read_rgb_np(gt_path), target)
                items.append((inp, gt, f"{k}_{name}"))
                if not train:
                    self.val_flat.append((inp, gt, f"{k}_{name}"))
            self.domain_caches.append((k, items))

    def __len__(self) -> int:
        if self.train:
            return len(self.domain_caches) * self.samples_per_domain
        return len(self.val_flat)

    def __getitem__(self, idx: int):
        if self.train:
            _, items = self.domain_caches[idx % len(self.domain_caches)]
            inp_np, gt_np, name = items[int(np.random.randint(0, len(items)))]
            if not self.gpu_aug:
                inp_np, gt_np = _fast_rrc_hflip(inp_np, gt_np, self.size, scale=(0.85, 1.0), ratio=(0.95, 1.05))
        else:
            inp_np, gt_np, name = self.val_flat[idx]

        inp_t = torch.from_numpy(inp_np).permute(2, 0, 1)
        gt_t = torch.from_numpy(gt_np).permute(2, 0, 1)
        if not self.return_u8:
            inp_t = inp_t.float().div_(255.0)
            gt_t = gt_t.float().div_(255.0)
        return inp_t, gt_t, name


class UnpairedDataset(Dataset):
    """Unpaired UIE evaluation dataset returning native full-resolution tensors."""

    def __init__(self, img_dir: str):
        self.files = [(os.path.join(img_dir, f), f) for f in _list_images(img_dir)]
        if not self.files:
            raise RuntimeError(f"No images found in {img_dir}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        path, name = self.files[idx]
        img = _read_rgb_np(path)
        return torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0), name
