"""Draw RGRG's region boxes on a chest X-ray, in original-image coordinates."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from dove_cxr.config import ANATOMICAL_REGIONS

# 29 boxes on one image are unreadable, so they are split into four anatomical groups.
REGION_GROUPS = {
    "Right lung (image left)": [0, 1, 2, 3, 4, 5, 6, 7],
    "Left lung (image right)": [8, 9, 10, 11, 12, 13, 14, 15],
    "Mediastinum and airway": [16, 17, 20, 21, 22, 23, 27],
    "Heart, clavicles, abdomen": [24, 25, 26, 18, 19, 28],
}
COLORS = ["#4C9BE8", "#F28E2B", "#59C36A", "#E15759", "#B07AA1", "#EDC948", "#76D7C4", "#FF9DA7"]


def draw_region_boxes(gray: np.ndarray, boxes: np.ndarray, detected: np.ndarray, out_path: str | Path, title: str = "") -> Path:
    """gray (H, W) uint8; boxes (29, 4) xyxy in ORIGINAL pixels; detected (29,) bool."""
    assert set(sum(REGION_GROUPS.values(), [])) == set(range(len(ANATOMICAL_REGIONS)))
    h, w = gray.shape
    fig, axes = plt.subplots(2, 2, figsize=(13, 13 * h / w + 1.2), dpi=110)
    for ax, (group, idxs) in zip(axes.ravel(), REGION_GROUPS.items()):
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
        handles, labels = [], []
        for k, j in enumerate(idxs):
            color = COLORS[k % len(COLORS)]
            name = ANATOMICAL_REGIONS[j]
            if detected[j]:
                x1, y1, x2, y2 = boxes[j]
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=1.8))
                ax.text(x1 + 0.006 * w, y1 + 0.006 * h, name, color=color, fontsize=7, va="top", ha="left",
                        bbox=dict(facecolor="black", alpha=0.55, pad=1, edgecolor="none"))
                handles.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor=color, linewidth=1.8))
                labels.append(name)
            else:
                handles.append(Rectangle((0, 0), 1, 1, fill=False, edgecolor="#888888", linewidth=1.0, linestyle=":"))
                labels.append(f"{name} (not detected)")
        ax.set_title(group, fontsize=11)
        ax.set_xlim(0, w)
        ax.set_ylim(h, 0)
        ax.axis("off")
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path
