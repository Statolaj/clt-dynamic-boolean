"""Run study workflows from a checkout, with or without the private microscopy inputs."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SYN = ROOT/"synthetic/code"
IMG = ROOT/"silicon/analysis/code"
SIL = ROOT/"silicon"


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", default="quick", choices=[
        "quick", "test", "synthetic", "images", "simulate", "full-images", "full-disks"])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--archive", type=Path, help="Local silicon.zip for images or full-images")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.archive and args.task not in ("images","full-images"):
        parser.error("--archive is used by images and full-images")
    for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    for folder in (SYN.parent/"figures", SYN.parent/"tables", IMG.parent/"data", IMG.parent/"raw"):
        folder.mkdir(exist_ok=True)
    if args.task == "test":
        run(SYN/"validate.py")
        run(SYN/"replay.py")
        run("-m","unittest","discover","-s",IMG.parent/"tests","-v")
    if args.task == "simulate":
        run(SYN/"simulate.py","--workers",args.workers)
    if args.task in ("quick","synthetic","simulate"):
        run(SYN/"summarize.py")
        run(SYN/"extended_figures.py")
        run(SYN/"dense_report.py", "--skip-plots")
        run(SYN/"paper.py")
    if args.task == "quick":
        run(IMG/"image_results.py")
        run(SIL/"make_figures.py", "--curves-only")
    if args.task in ("images", "full-images"):
        run(IMG/"prepare.py", *(["--archive", args.archive.resolve()] if args.archive else []))
        run(IMG/"check_frozen_regions.py")
        run(IMG/"check_detector_peaks.py")
    if args.task in ("full-images","full-disks"):
        if args.task == "full-disks":
            from shutil import copyfile
            for cat in (SIL/"reference").glob("particles_*.csv"):
                copyfile(cat, IMG.parent/"data"/cat.name)
        for script in ("draw_centres", "run_shared_clock"):
            run(IMG/f"{script}.py","--cache",SIL/".centre-cache","--workers",args.workers)
    if args.task == "full-images":
        run(IMG/"run_pixels.py","--workers",args.workers)
        for script in ("pixel_observations","summarize_shared_clock","check_image_tests",
                       "validate_revision","compact"):
            run(IMG/f"{script}.py")
        run(IMG/"image_results.py","--archive",IMG.parent/"data/statistics.npz")
    if args.task in ("images","full-images"):
        run(SIL/"make_figures.py")
        run(SIL/"make_pixel_figures.py")


if __name__ == "__main__":
    main()
