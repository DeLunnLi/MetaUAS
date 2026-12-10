from __future__ import annotations

import io
import json
import os
import random
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torchvision.transforms as T
from PIL import Image
from torch.utils.data import Dataset


REALIAD_CLASS_NAMES = [
    "audiojack",
    "bottle_cap",
    "button_battery",
    "end_cap",
    "eraser",
    "fire_hood",
    "mint",
    "mounts",
    "pcb",
    "phone_battery",
    "plastic_nut",
    "plastic_plug",
    "porcelain_doll",
    "regulator",
    "rolled_strip_base",
    "sim_card_set",
    "switch",
    "tape",
    "terminalblock",
    "toothbrush",
    "toy",
    "toy_brick",
    "transistor1",
    "u_block",
    "usb",
    "usb_adaptor",
    "vcpill",
    "wooden_beads",
    "woodstick",
    "zipper",
]


def _zip_uri(zip_path: str, inner_path: str) -> str:
    return f"zip://{zip_path}::{inner_path}"


class RealIADDataset(Dataset):
    """Real-IAD dataset supporting both extracted directories and per-category .zip archives."""

    def __init__(
        self,
        dataset_path: str,
        class_name: str,
        resize_shape: Tuple[int, int] = (256, 256),
        normal_image_override: Optional[str] = None,
        meta_json: Optional[str] = None,
    ):
        self.dataset_path = str(dataset_path)
        self.class_name = class_name
        self.normal_image_override = normal_image_override
        self.meta_json = meta_json

        self._cat_dir = Path(self.dataset_path) / self.class_name
        self._zip_path = Path(self.dataset_path) / f"{self.class_name}.zip"
        self._use_zip = (not self._cat_dir.is_dir()) and self._zip_path.is_file()
        self._zf: Optional[zipfile.ZipFile] = None
        self._zip_names: set[str] = set()
        if self._use_zip:
            with zipfile.ZipFile(self._zip_path, "r") as zf:
                self._zip_names = set(zf.namelist())

        self.train_normal_paths, self.test_img_paths, self.test_label_paths, self.test_mask_paths = (
            self._load_splits()
        )

        self.transform_image = T.Compose(
            [
                T.Resize(resize_shape, Image.LANCZOS),
                T.CenterCrop(resize_shape[0]),
                T.ToTensor(),
            ]
        )

    def _resolve_zip_entry(self, rel_path: str) -> Optional[str]:
        cand1 = f"{self.class_name}/{rel_path}"
        if cand1 in self._zip_names:
            return cand1
        if rel_path in self._zip_names:
            return rel_path
        return None

    def _resolve_path(self, rel_path: str) -> Optional[str]:
        if self._use_zip:
            entry = self._resolve_zip_entry(rel_path)
            return _zip_uri(str(self._zip_path), entry) if entry else None
        cand1 = self._cat_dir / rel_path
        if cand1.is_file():
            return str(cand1)
        cand2 = Path(self.dataset_path) / rel_path
        if cand2.is_file():
            return str(cand2)
        return None

    def _open_rgb(self, path: str) -> Image.Image:
        if path.startswith("zip://"):
            zpath, inner = path[6:].split("::", 1)
            if self._zf is None or self._zf.filename != zpath:
                self._zf = zipfile.ZipFile(zpath, "r")
            return Image.open(io.BytesIO(self._zf.read(inner))).convert("RGB")
        return Image.open(path).convert("RGB")

    def _load_splits(self) -> Tuple[List[str], List[str], List[int], List[Optional[str]]]:
        meta_path = self.meta_json
        if not meta_path:
            default_meta = Path(self.dataset_path) / "meta.json"
            if default_meta.is_file():
                meta_path = str(default_meta)

        train_normals: List[str] = []
        test_imgs: List[str] = []
        test_labels: List[int] = []
        test_masks: List[Optional[str]] = []

        if meta_path and os.path.isfile(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            for it in meta.get("train", {}).get(self.class_name, []):
                p = self._resolve_path(it["img_path"])
                if p:
                    train_normals.append(p)
            for it in meta.get("test", {}).get(self.class_name, []):
                p = self._resolve_path(it["img_path"])
                if not p:
                    continue
                lb = int(it.get("anomaly", 0))
                mp = self._resolve_path(it["mask_path"]) if (lb != 0 and it.get("mask_path")) else None
                test_imgs.append(p)
                test_labels.append(lb)
                test_masks.append(mp)
            return train_normals, test_imgs, test_labels, test_masks

        # Fallback: auto-scan OK/ and NG/ when no meta.json is provided
        if self._use_zip:
            all_imgs = sorted(n for n in self._zip_names if n.lower().endswith((".jpg", ".jpeg")))
            ok_imgs = [_zip_uri(str(self._zip_path), n) for n in all_imgs if "/OK/" in n or n.startswith("OK/")]
            ng_entries = [n for n in all_imgs if "/NG/" in n or n.startswith("NG/")]
            mid = max(1, len(ok_imgs) // 2)
            train_normals = ok_imgs[:mid]
            for p in ok_imgs[mid:]:
                test_imgs.append(p)
                test_labels.append(0)
                test_masks.append(None)
            for n in ng_entries:
                mask_n = os.path.splitext(n)[0] + ".png"
                test_imgs.append(_zip_uri(str(self._zip_path), n))
                test_labels.append(1)
                test_masks.append(_zip_uri(str(self._zip_path), mask_n) if mask_n in self._zip_names else None)
        else:
            ok_imgs = sorted(str(p) for p in (self._cat_dir / "OK").rglob("*.jpg"))
            ng_imgs = sorted(str(p) for p in (self._cat_dir / "NG").rglob("*.jpg"))
            mid = max(1, len(ok_imgs) // 2)
            train_normals = ok_imgs[:mid]
            for p in ok_imgs[mid:]:
                test_imgs.append(p)
                test_labels.append(0)
                test_masks.append(None)
            for p in ng_imgs:
                mp = os.path.splitext(p)[0] + ".png"
                test_imgs.append(p)
                test_labels.append(1)
                test_masks.append(mp if os.path.isfile(mp) else None)

        return train_normals, test_imgs, test_labels, test_masks

    def __len__(self) -> int:
        return len(self.test_img_paths)

    def __getitem__(self, idx: int):
        img = self.transform_image(self._open_rgb(self.test_img_paths[idx]))
        return img, self.test_label_paths[idx], self.test_mask_paths[idx]

    def get_random_normal_image(self):
        if self.normal_image_override:
            path = self.normal_image_override
        else:
            if not self.train_normal_paths:
                raise RuntimeError(f"No normal train images found for Real-IAD class {self.class_name}")
            path = random.choice(self.train_normal_paths)
        return self.transform_image(self._open_rgb(path))
