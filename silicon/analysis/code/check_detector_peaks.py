"""Check all retained candidate coordinates and scales against their observed response."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, gaussian_laplace, maximum_filter

data = Path(__file__).resolve().parents[1] / 'data'
scales = np.linspace(2., 14., 16)
count = 0
if len(list(data.glob("gray_*.npy"))) != 6:
    raise FileNotFoundError("Prepare all six grayscale regions first.")
for image in sorted(data.glob('gray_*.npy')):
    tag = image.stem.removeprefix('gray_')
    gray = np.load(image)
    smooth = gaussian_filter(1. - gray, 1.)
    response = np.stack([-s*s*gaussian_laplace(smooth, s) for s in scales], axis=-1)
    maxima = maximum_filter(response, size=3)
    cat = pd.read_csv(data / f'particles_{tag}.csv', float_precision='round_trip')
    for disk in cat.itertuples():
        k = np.argmin(np.abs(scales - disk.raw_radius_px / np.sqrt(2)))
        idx = int(disk.y_px), int(disk.x_px), k
        assert np.isclose(np.sqrt(2)*scales[k], disk.raw_radius_px) and response[idx] > .065
        np.testing.assert_allclose(response[idx], maxima[idx], atol=1.e-14, rtol=0)
        count += 1
print(f'Verified every retained LoG maximum ({count} circles across six panels).')
