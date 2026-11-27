"""Localize segmented targets in the head and wrist RGB-D frames."""
import os
from pathlib import Path

import numpy as np


def load_segmenter():
    from object_vision.segmenter import Segmenter

    key_file = Path.home() / '.config/sam3/openai_api_key'
    if not os.environ.get('OPENAI_API_KEY') and key_file.is_file():
        os.environ['OPENAI_API_KEY'] = key_file.read_text().strip()
    return Segmenter()


def consistent_mask(view, mask):
    depth = view.depth
    if mask.shape != depth.shape:
        raise ValueError('Object mask and depth must use the same pixel grid')
    usable = np.isfinite(depth) & (depth > .065) & (depth < 3)
    selected = mask.astype(bool) & usable
    # Apply the same local depth test as View.point(thin=True).
    padded = np.pad(np.where(usable, depth, np.nan), 2, constant_values=np.nan)
    counts = np.zeros(depth.shape, dtype=np.uint8)
    height, width = depth.shape
    for dy in range(5):
        for dx in range(5):
            counts += np.abs(padded[dy:dy+height, dx:dx+width] - depth) < .004
    return selected & (counts >= 3)


def supported_mask(view, mask, anchor, support):
    depth = view.depth
    selected = consistent_mask(view, mask)
    rows, cols = np.where(selected)
    xyz = view.xyz(rows, cols, depth[rows, cols])
    selected[rows, cols] = (np.linalg.norm(xyz[:, :2] - anchor[:2], axis=1) < .082) & (xyz[:, 2] > support)
    return selected


def head_anchor(view, mask):
    """Prefer interior pixels with local depth and a measurable support below."""
    import cv2

    eligible = consistent_mask(view, mask)
    interior = cv2.distanceTransform(eligible.astype(np.uint8), cv2.DIST_L2, 5)
    last_error = 'no depth-supported pixels'
    for _ in range(12):
        _, radius, _, (x, y) = cv2.minMaxLoc(interior)
        if radius <= 0:
            break
        try:
            coarse = view.point(y, x, thin=True)
            support = view.support_height(coarse)
            if coarse[2] <= support + .006:
                raise ValueError('selected surface is at support height')
            height, width = eligible.shape
            anchor = [round(1000*y/(height-1)), round(1000*x/(width-1))]
            return anchor, coarse, support
        except ValueError as exc:
            last_error = str(exc)
            cv2.circle(interior, (x, y), max(2, round(radius)), 0, -1)
    raise ValueError(f'SAM 3 head localization failed: {last_error}')
