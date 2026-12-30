"""Observed disk/pixel comparisons on a common clock, from the frozen image data."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.ndimage import label
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist
if __package__:
    from .clock import pixel_arrivals
else:
    from clock import pixel_arrivals

DATA = Path(__file__).resolve().parents[1] / "data"
DURATIONS = (1.5, 2, 3, 5, 10, 15)
WINDOW = (0.25, 0.75)
LEVELS = (0.25, 0.50, 0.75)
NEIGHBOURS = np.ones((3, 3), dtype=int)


def disk_labels(adjacency, marks, level):
    active = marks <= level
    count, components = connected_components(adjacency[np.ix_(active, active)], directed=False)
    labels = np.full(marks.shape, -1, dtype=int)
    labels[active] = components
    return count, labels


def disk_interval_rank(adjacency, marks):
    early, late = WINDOW
    _, late_labels = disk_labels(adjacency, marks, late)
    return int(np.unique(late_labels[marks <= early]).size)


def compare_panel(duration, data):
    tag = f"{duration:g}"
    disks = pd.read_csv(data / f"particles_{tag}.csv", float_precision="round_trip")
    gray = np.load(data / f"gray_{tag}.npy")
    field = pixel_arrivals(gray)
    xy = disks[["x_px", "y_px"]].to_numpy()
    if not np.equal(xy, xy.astype(int)).all():
        raise ValueError("Frozen disk centres must be source-pixel indices")
    if (xy < 0).any() or (xy >= gray.shape[::-1]).any():
        raise ValueError("Disk centre outside its frozen region")
    col, row = (xy.astype(int) // 2).T
    # Each source pixel belongs to one image block, including at block boundaries.
    shared = field[row, col]
    np.testing.assert_array_equal(shared, disks["arrival"])
    radii = disks["raw_radius_px"].to_numpy()
    # The segment between two centres lies in the rectangular observation window.
    # Thus any intersecting disk pair also meets inside the window.
    adjacency = cdist(xy, xy) <= radii[:, None] + radii[None, :]
    times = np.unique(np.r_[0., field.ravel(), LEVELS, 1.5])
    records = []
    for u in times:
        disk_count, _ = disk_labels(adjacency, shared, u)
        _, pixel_count = label(field <= u, structure=NEIGHBOURS)
        records.append((duration, u, np.count_nonzero(shared <= u), disk_count,
                        pixel_count))
    events = pd.DataFrame(records, columns=[
        "etch_min", "u", "shared_disks_arrived", "shared_disk_H0",
        "pixel_H0"])
    interval = events[events.u.between(*WINDOW)]
    steps = np.diff(interval.u)
    def mean_gap(column):
        discrepancy = (interval[column] - interval.pixel_H0).abs().to_numpy()
        return float(np.dot(steps, discrepancy[:-1]) / (WINDOW[1] - WINDOW[0]))

    late_pixels, _ = label(field <= WINDOW[1], structure=NEIGHBOURS)
    summary = dict(
        etch_min=duration,
        shared_mean_abs_gap=mean_gap("shared_disk_H0"),
        shared_disk_persistent_H0=disk_interval_rank(adjacency, shared),
        pixel_persistent_H0=int(np.unique(late_pixels[field <= WINDOW[0]]).size))
    marks = disks[["x_px", "y_px", "raw_radius_px"]].copy()
    marks.insert(0, "etch_min", duration)
    marks["block_col"], marks["block_row"] = col, row
    marks["shared_arrival"] = shared

    # Compare component counts to the separately computed persistence vectors
    # on their own complete event grids. Restore exact event labels from marks.
    indexed = events.set_index("u")
    for name, native, column in [("grain", shared, "shared_disk_H0"),
                                 ("pixel", field, "pixel_H0")]:
        grid = np.unique(np.r_[0., native.ravel(), 1.5])
        expected = pd.read_csv(data / f"observed_{tag}_{name}_primary.csv")
        original_curve = expected[[f"B0_{j}" for j in range(len(grid))]].iloc[0].to_numpy()
        np.testing.assert_array_equal(indexed.loc[grid, column], original_curve)
    if duration == 3:
        np.testing.assert_array_equal(field, np.load(data / "filtration_3_pixel_primary.npy"))
        for name, key in [("grain", "shared_disk_persistent_H0"), ("pixel", "pixel_persistent_H0")]:
            bars = pd.read_csv(data / f"diagram_3_{name}_primary.csv", float_precision="round_trip")
            spanning = (bars.dimension == 0) & (bars.birth <= WINDOW[0]) & (bars.death > WINDOW[1])
            assert summary[key] == spanning.sum()
    return marks, events, summary


def run(data=DATA):
    catalogues, curves, summary_rows = [], [], []
    for duration in DURATIONS:
        marks, events, summary = compare_panel(duration, data)
        catalogues.append(marks)
        curves.append(events)
        summary_rows.append(summary)
    marks = pd.concat(catalogues, ignore_index=True)
    events = pd.concat(curves, ignore_index=True)
    summaries = pd.DataFrame(summary_rows)
    marks.to_csv(data / "shared_clock_marks.csv", index=False)
    events.to_csv(data / "shared_clock_H0_curves.csv", index=False)
    summaries.to_csv(data / "shared_clock_interval_summary.csv", index=False)
    detail = events[(events.etch_min == 3) & events.u.between(*WINDOW)]
    detail.to_csv(data / "comparison_3min_H0.csv", index=False)
    result = next(row for row in summary_rows if row["etch_min"] == 3)
    (data / "comparison_3min_interval.json").write_text(
        json.dumps({"interval": WINDOW, **result}, indent=2) + "\n")
    return marks, events


if __name__ == "__main__":
    run()
