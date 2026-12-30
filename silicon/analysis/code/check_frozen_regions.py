"""Read the supplied montage and verify the exact frozen grayscale arrays."""
from pathlib import Path
import hashlib
import json
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parents[1]
config = json.loads((root / "protocol.json").read_text())
montage = root.parent / "source/working_montage.png"
assert hashlib.sha256(montage.read_bytes()).hexdigest() == config["input_sha256"]
with Image.open(montage) as source:
    image = source.convert("RGB")
    weights = np.array([0.2125, 0.7154, 0.0721])
    for tag, panel in config["panels"].items():
        rgb = np.array(image.crop(panel["box"]), dtype=float) / 255.
        gray = rgb @ weights
        np.testing.assert_array_equal(gray, np.load(root / f'data/gray_{tag}.npy'))
print("Matched the montage hash and all six frozen grayscale arrays exactly.")
