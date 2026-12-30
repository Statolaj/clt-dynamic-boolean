"""One filtration clock for both representations, using zero-based source-pixel indices."""
import numpy as np
from scipy.stats import rankdata

def pixel_arrivals(gray):
    height,width=gray.shape
    if height%2 or width%2:
        raise ValueError("Frozen regions must contain whole 2 by 2 blocks")
    minima=gray.reshape(height//2,2,width//2,2).min(axis=(1,3))
    return 1.5*rankdata(minima,method="max").reshape(minima.shape)/minima.size

def centre_marks(gray,xy):
    xy=np.asarray(xy)
    if not np.all(xy==xy.astype(int)) or np.any(xy<0) or np.any(xy>=gray.shape[::-1]):
        raise ValueError("Disk centres must be source-pixel indices within the ROI")
    col,row=(xy.astype(int)//2).T
    return pixel_arrivals(gray)[row,col]
