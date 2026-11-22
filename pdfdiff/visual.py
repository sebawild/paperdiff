"""Mode 1: compare rectangles as images.

Each rectangle is scaled to a fixed grid (so that a two-column reprint and a
one-column preprint of the same paragraph are comparable at all) and turned
into an ink-coverage map.  Similarity is a soft Dice coefficient

    2 * sum(min(a, b)) / (sum(a) + sum(b))

rather than a plain mean absolute difference: page images are ~95% white, so
mean |a-b| makes *every* pair of paragraphs look 96% identical and the
threshold becomes unusable.  Dice only counts ink and is well spread over
[0, 1].  A mild aspect-ratio factor keeps a one-line heading from matching a
twenty-line paragraph that happens to have similar ink density.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
from PIL import Image

from .document import Block, Document

GRID = (24, 32)  # (rows, cols) of the signature


def signature(crop: np.ndarray, grid=GRID) -> np.ndarray:
    """Ink coverage per cell, in [0, 1]."""
    if crop.size == 0:
        return np.zeros(grid, dtype=np.float32)
    ink = (255 - crop.astype(np.float32)) / 255.0
    img = Image.fromarray((ink * 255).astype(np.uint8))
    small = img.resize((grid[1], grid[0]), Image.BILINEAR)
    a = np.asarray(small, dtype=np.float32) / 255.0
    mx = a.max()
    if mx > 1e-6:
        a = a / mx  # normalise for stroke weight / dpi differences
    return a


def signatures(doc: Document) -> np.ndarray:
    return np.stack([signature(doc.crop(b)).ravel() for b in doc.blocks]) \
        if doc.blocks else np.zeros((0, GRID[0] * GRID[1]), dtype=np.float32)


def aspects(doc: Document) -> np.ndarray:
    return np.array([max(1e-3, b.rect.w / max(1, b.rect.h)) for b in doc.blocks],
                    dtype=np.float32)


def similarity_matrix(a: Document, b: Document, aspect_weight: float = 0.35
                      ) -> np.ndarray:
    """Pairwise visual similarity of every rectangle of `a` with every one of `b`."""
    SA, SB = signatures(a), signatures(b)
    n, m = len(SA), len(SB)
    out = np.zeros((n, m), dtype=np.float32)
    if n == 0 or m == 0:
        return out
    sumB = SB.sum(1)
    ar_a, ar_b = aspects(a), aspects(b)
    for i in range(n):
        ai = SA[i]
        inter = np.minimum(ai[None, :], SB).sum(1)
        dice = 2.0 * inter / np.maximum(1e-6, ai.sum() + sumB)
        ratio = np.minimum(ar_a[i], ar_b) / np.maximum(ar_a[i], ar_b)
        out[i] = dice * ((1.0 - aspect_weight) + aspect_weight * ratio)
    return np.clip(out, 0.0, 1.0)


def diff_image(crop_a: np.ndarray, crop_b: np.ndarray) -> np.ndarray:
    """RGB overlay of two rectangles: red = only in A, blue = only in B."""
    h = max(crop_a.shape[0], crop_b.shape[0], 1)
    w = max(crop_a.shape[1], crop_b.shape[1], 1)

    def fit(c):
        if c.size == 0:
            return np.zeros((h, w), dtype=np.float32)
        img = Image.fromarray(c).resize((w, h), Image.BILINEAR)
        return (255 - np.asarray(img, dtype=np.float32)) / 255.0

    A, B = fit(crop_a), fit(crop_b)
    both = np.minimum(A, B)
    only_a = np.clip(A - B, 0, 1)
    only_b = np.clip(B - A, 0, 1)
    r = 1.0 - (both * 0.75 + only_b)
    g = 1.0 - (both * 0.75 + only_a + only_b)
    bl = 1.0 - (both * 0.75 + only_a)
    return (np.stack([r, g, bl], -1) * 255).astype(np.uint8)
