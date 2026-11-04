"""v3 dataset: reads the v3 cache (see cloud/modal_v3.py::prepare_v3).

Augmentation (training only) is applied to the IMAGE and the TOOTH mask by one affine warp; the keypoint heatmaps and
the crest raster are REGENERATED from the transformed coordinates, so peaks stay exactly 1.0 and the crest keeps its
nominal thickness (warping a 7-px raster would change the thickness by the scale factor and contaminate the
thickness experiment).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

S = 512


def gauss_heatmap(points_xy, sigma: float = 8.0) -> np.ndarray:
    hm = np.zeros((S, S), np.float32)
    r = int(3 * sigma)
    for x, y in np.atleast_2d(points_xy).reshape(-1, 2):
        cx, cy = int(round(x)), int(round(y))
        if not (0 <= cx < S and 0 <= cy < S):
            continue
        x0, x1, y0, y1 = max(0, cx - r), min(S, cx + r + 1), max(0, cy - r), min(S, cy + r + 1)
        xs, ys = np.arange(x0, x1) - cx, np.arange(y0, y1) - cy
        g = np.exp(-(xs[None, :] ** 2 + ys[:, None] ** 2) / (2 * sigma ** 2))
        hm[y0:y1, x0:x1] = np.maximum(hm[y0:y1, x0:x1], g)
    return hm


def polylines_raster(polys_xy, thickness: int) -> np.ndarray:
    m = np.zeros((S, S), np.uint8)
    for pl in polys_xy:
        pl = np.asarray(pl, np.float32)
        if len(pl) >= 2:
            cv2.polylines(m, [np.clip(np.round(pl), 0, S - 1).astype(np.int32).reshape(-1, 1, 2)], False, 1, thickness)
    return m


def random_affine(rng: np.random.Generator, flip_p=0.5, rot_deg=7.0, scale=(0.9, 1.1), shift=0.05) -> np.ndarray:
    """2x3 matrix about the image centre: optional horizontal flip, rotation, scale, translation."""
    ang = np.deg2rad(rng.uniform(-rot_deg, rot_deg))
    sc = rng.uniform(*scale)
    c, s = np.cos(ang) * sc, np.sin(ang) * sc
    flip = -1.0 if rng.random() < flip_p else 1.0
    A = np.array([[c * flip, -s], [s * flip, c]], np.float64)
    ctr = np.array([S / 2 - 0.5, S / 2 - 0.5])
    t = ctr - A @ ctr + rng.uniform(-shift, shift, 2) * S
    return np.hstack([A, t[:, None]])


def apply_affine_pts(pts: np.ndarray, M: np.ndarray) -> np.ndarray:
    pts = np.atleast_2d(pts).reshape(-1, 2).astype(np.float64)
    return (pts @ M[:, :2].T + M[:, 2]).astype(np.float32)


class V3Dataset(Dataset):
    def __init__(self, root: str | Path, split: str, thickness: int = 7, augment: bool = False,
                 seed: int = 0, sigma: float = 8.0, max_samples: int | None = None):
        self.paths = sorted((Path(root) / split).glob("*.npz"))
        if max_samples:
            self.paths = self.paths[:max_samples]
        if not self.paths:
            raise FileNotFoundError(f"no .npz in {Path(root) / split}")
        self.split, self.thickness, self.augment, self.sigma = split, thickness, augment, sigma
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, e: int):
        self._epoch = e

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i: int) -> dict:
        p = self.paths[i]
        z = np.load(p, allow_pickle=True)
        img = z["image"].astype(np.float32)
        tooth = z["tooth_mask"].astype(np.uint8)
        if not self.augment:
            bone = z[f"bone{self.thickness}"].astype(np.uint8)
            cej_hm, apx_hm = z["cej_hm"].astype(np.float32), z["apex_hm"].astype(np.float32)
        else:
            rng = np.random.default_rng([self.seed, self._epoch, i])
            M = random_affine(rng)
            img = cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            tooth = cv2.warpAffine(tooth, M, (S, S), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            a, b = 1.0 + rng.uniform(-0.15, 0.15), rng.uniform(-0.15, 0.15) * 0.5
            img = np.clip(img * a + b, 0.0, 1.0).astype(np.float32)
            polys = [apply_affine_pts(q, M) for q in z["polylines_xy"]]
            bone = polylines_raster(polys, self.thickness)
            cej_hm = gauss_heatmap(apply_affine_pts(z["cej_xy"], M), self.sigma)
            apx_hm = gauss_heatmap(apply_affine_pts(z["apex_xy"], M), self.sigma)
        return dict(
            image=torch.from_numpy(img)[None],
            tooth=torch.from_numpy(tooth.astype(np.int64))[None],
            bone=torch.from_numpy(bone.astype(np.int64))[None],
            kp=torch.from_numpy(np.stack([cej_hm, apx_hm])),
            image_id=p.stem,
        )
