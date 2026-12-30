"""Prepare the six observed panels from local, untracked source images."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import rankdata
from clock import centre_marks, pixel_arrivals
from core import columns, summary_diagrams, T
from disk_backend import disk_nerve
from pixel_observations import barcode

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "source"
REF = ROOT.parent / "reference"
DATA = ROOT / "data"
CFG = json.loads((ROOT / "protocol.json").read_text())
HASHES = {
    "working_montage.png": CFG["input_sha256"],
    "original_figure.png": "b670a19d8cd1e550760ba5b383bb77ac9909989327d172769a6fc190eafe29b8",
    "Iandolo_Figure_1_original.pdf": "8b433225076472e40b10c7730b9aab70a244a16d60faf95ab4319a09e7a83af1",
}


def source_files(archive=None):
    SOURCE.mkdir(exist_ok=True)
    if archive:
        # Never extract arbitrary paths or run code from the private archive.
        with zipfile.ZipFile(archive) as z:
            for name, digest in HASHES.items():
                entry = z.getinfo("silicon/source/" + name)
                if entry.file_size > 2_000_000:
                    raise ValueError(f"Unexpected input size for {name}")
                content = z.read(entry)
                if hashlib.sha256(content).hexdigest() != digest:
                    raise ValueError(f"Unexpected source file: {name}")
                target = SOURCE / name
                if target.exists() and target.read_bytes() != content:
                    raise FileExistsError(f"Refusing to overwrite {target}")
                target.write_bytes(content)
    for name, digest in HASHES.items():
        path = SOURCE / name
        if not path.exists() and name != "working_montage.png":
            continue
        if not path.exists():
            raise SystemExit("Missing silicon/source/working_montage.png. See README or use --archive.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected input hash: {name}")


def save_observed(stem, grid, bars):
    counts = summary_diagrams(bars, grid)
    pd.DataFrame([counts], columns=columns(grid)).to_csv(DATA/f"observed_{stem}.csv", index=False)
    pd.DataFrame({"u":grid}).to_csv(DATA/f"grid_{stem}.csv", index=False)
    rows = [(p, b, d) for p, diagram in enumerate(bars) for b, d in diagram]
    pd.DataFrame(rows, columns=["dimension","birth","death"]).to_csv(DATA/f"diagram_{stem}.csv", index=False)


def prepare():
    DATA.mkdir(exist_ok=True)
    for name in ("curve_means.csv", "roi_manifest.csv"):
        shutil.copyfile(REF/name, DATA/name)
    with Image.open(SOURCE/"working_montage.png") as original:
        image = original.convert("RGB")
    for tag, cfg in CFG["panels"].items():
        rgb = np.asarray(image.crop(cfg["box"]), dtype=float) / 255.
        gray = rgb @ np.array([.2125,.7154,.0721])
        np.save(DATA/f"gray_{tag}.npy", gray)
        filename = f"particles_{tag}.csv"
        shutil.copyfile(REF/filename, DATA/filename)
        cat = pd.read_csv(DATA/filename, float_precision="round_trip")
        xy = cat[["x_px", "y_px"]].values
        marks = centre_marks(gray, xy)
        np.testing.assert_array_equal(marks, cat.arrival)
        h, w = gray.shape
        g = cfg["guard_px"]
        grid = np.unique(np.r_[0., marks, T])
        for sc, box in [("primary", None), ("guarded", [g,g,w-g,h-g])]:
            bars = disk_nerve(xy, cat.raw_radius_px.values, marks, box)
            save_observed(f"{tag}_grain_{sc}", grid, bars)
        primary = pixel_arrivals(gray)
        minima = gray[:h//4*4,:w//4*4].reshape(h//4,4,w//4,4).min(axis=(1,3))
        coarse = T*rankdata(minima, method="max").reshape(minima.shape)/minima.size
        m = g//2
        for sc, field in [("primary", primary), ("guarded", primary[m:-m,m:-m]), ("coarse4", coarse)]:
            times = coarse if sc == "coarse4" else primary
            grid = np.unique(np.r_[0., times.ravel(), T])
            save_observed(f"{tag}_pixel_{sc}", grid, [barcode(field, p) for p in (0, 1)])
        if tag == "3":
            np.save(DATA/"filtration_3_pixel_primary.npy", primary)
        print(f"{tag} min: verified marks for {len(cat)} disks and computed five observed filtrations.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    source_files(args.archive)
    prepare()
