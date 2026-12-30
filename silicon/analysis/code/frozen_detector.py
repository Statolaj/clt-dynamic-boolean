"""Original catalogue detector. Run from anywhere to check all six archived ROIs.
Requires scikit-image 0.26.0 as in the original image pipeline.
"""
from pathlib import Path
import math
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from clock import centre_marks


def detect(gray):
    """Frozen historical LoG recipe with explicit ties and pixel coordinates."""
    from skimage.feature import blob_log
    darkness = 1 - gray
    h, w = gray.shape
    yy, xx = np.mgrid[:h, :w]
    raw = blob_log(
        gaussian_filter(darkness, 1),
        min_sigma=2,
        max_sigma=14,
        num_sigma=16,
        threshold=0.065,
        overlap=0.45,
    )
    cand = []
    for y, x, sigma in raw:
        r = math.sqrt(2) * sigma
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        centre = d2 <= max(1.5, 0.55 * r) ** 2
        ring = (d2 <= (1.2 * r) ** 2) & ~centre
        score = darkness[centre].mean() - 0.25 * darkness[ring].mean()
        cand.append((y, x, r, score))
    cand = np.array(cand)
    cand = cand[cand[:, 3] > np.quantile(cand[:, 3], 0.12)]
    kept = []
    for y, x, r, score in cand[np.argsort(-cand[:, 3])]:
        if any(math.hypot(x - k[1], y - k[0]) < 0.75 * min(r, k[2]) for k in kept):
            continue
        kept.append((y, x, r, score))
    rows = []
    for y, x, r, score in kept:
        if r < 3 or r > 22:
            continue
        d2 = (xx - x) ** 2 + (yy - y) ** 2
        if darkness[d2 <= max(2, 0.45 * r) ** 2].mean() < 0.42:
            continue
        q = np.quantile(gray[d2 <= max(2, 0.65 * r) ** 2], 0.05)
        rows.append([x, y, r, q, score])
    p = pd.DataFrame(
        rows, columns=["x_px", "y_px", "raw_radius_px", "q05_gray", "score"]
    )
    p["arrival"] = centre_marks(gray, p[["x_px", "y_px"]].to_numpy())
    return p.sort_values(["y_px", "x_px"]).reset_index(drop=True)

if __name__ == "__main__":
    data = Path(__file__).resolve().parents[1] / "data"
    if len(list(data.glob("gray_*.npy"))) != 6:
        raise FileNotFoundError("Prepare all six grayscale regions first.")
    for image in sorted(data.glob("gray_*.npy")):
        name = image.stem.removeprefix("gray_")
        catalogue = detect(np.load(image))
        saved = pd.read_csv(data / f"particles_{name}.csv")
        np.testing.assert_allclose(catalogue, saved[catalogue.columns], atol=1e-12, rtol=1e-12)
        print(f"{name} min: {len(catalogue)} catalogue entries")
