# Zigzag persistent Betti numbers in dynamic Boolean models

Python code for the empirical analysis in *Functional CLT for zigzag persistent Betti numbers in dynamic Boolean models* by Nikolaj N. Lundbye, Rasmus S. Davidsen and Christian Hirsch.

The first experiment follows connected components of a union of disks as particles arrive and disappear. The second compares two representations of black silicon images. Both use the intervals [0.2, 0.6], [0.6, 1.0] and [1.0, 1.4]. A bar contributes to the count on [s, t] if it is born by s and dies strictly after t.

## Quick start

Use Python 3.12. Run the following in the directory containing `run.py`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python run.py test
python run.py quick
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell.

The quick run uses the supplied numerical data. It requires no microscopy images, compiler, LaTeX installation or network connection after setup. It checks all 144 synthetic rejection rates and all 36 sets of image-test results against the reference CSVs. The tests also compare the graph calculation with 1,680 independently computed zigzag ranks over the field of two elements. Optional GUDHI and microscopy checks are skipped when unavailable.

## Finding a result

| Paper | Output |
| --- | --- |
| Section 7.2, size and power | `synthetic/data/rejections.csv` |
| Variance scaling and fitted Normal distances | `synthetic/data/variance.csv` and `coordinate_diagnostics.csv` |
| Table 2, dense regime | `synthetic/data/dense_table.csv` and `dense_normality.csv` |
| Figures 8–11 | `synthetic/figures/{null_quantiles,finite_projections,dense_nonmonotone,power_combined}.pdf` |
| Section 7.3, global and quadratic tests | `silicon/analysis/data/image_tests.csv` and `guarded.csv` |
| Appendix A, original and additional pilots | `silicon/analysis/data/all_pilots.csv` and `pilot_sensitivity.csv` |
| Disk separation and adjusted lattice p-values | `silicon/analysis/data/separation.csv` |
| Figures 14 and 17 | `silicon/black_silicon_figures/` |
| Figures 12, 13, 15 and 16 | Same folder after the optional image run below |

Figure 11 is a Matplotlib version of the paper's TikZ plot. It uses the same 64 power estimates with dashed lines for the monotone regime. Figure 10 uses n = 100 and intensities 9.6, 10 and 11. The programs also write a few additional diagnostic plots.

## What the quick run recomputes

- **Synthetic data.** The compressed CSV contains 31,444 paired trials. Columns M1–M3 and NM1–NM3 hold the counts for the monotone and non-monotone regimes in chronological order. Each pair shares centers, radii and arrivals. The program refits the pilot covariance and recalculates both tests, the fitted Normal distances and the simulation summaries.
- **Black silicon.** The repository includes disk catalogs, numerical curve summaries and a compact archive of simulation results. The global statistic D is stored per realization, since computing it from scratch requires the full event curves. The program recomputes its Monte Carlo p-values, refits the quadratic statistic Q from the six counts, and applies the Holm correction. Figure 14 and Figure 17 use saved curve means.
- **Pilot sensitivity.** Pilot 0 uses the original 512 draws. Pilots 1–19 use consecutive disjoint blocks of 512 from the first 9,728 calibration draws. The same 1,000 evaluation draws are used throughout. The sensitivity table summarizes only the 19 additional pilots and reports percentages. The size columns in `image_tests.csv` are proportions.

For example, the original disk pilot at 1.5 minutes gives 14.8% Gaussian rejections. The additional pilots give 6.1% to 21.2%, with rank four throughout.

## Generate new trials with the paper's seeds

These runs take considerably longer. Increase the worker count only if memory permits. Use a separate working copy for experiments that change the parameters or seeds, since the scripts compare results to the published design.

```bash
python run.py simulate --workers 4
python run.py full-disks --workers 4
```

The first command regenerates the paired trials, replacing the working copy of `synthetic/data/synthetic_trials.csv.gz`, and runs the synthetic analysis. The second generates the 30 disk simulation files from the six catalogs. It writes the disk results under `silicon/analysis/raw/` without requiring the source images. To repeat the entire combined analysis, use `full-images` below.

The original runs used three compiled counting routines. This distribution uses Python, NumPy and SciPy instead. The synthetic calculation uses sparse connected components. The disk calculation checks common intersections through dimension two and reduces triangle boundaries over the field of two elements. The pixel calculation uses eight neighbors for occupied squares and four for the complement, including the exterior. These implementations favor readability over simulation speed.

## Local microscopy inputs

The microscopy figures and grayscale crops are excluded from this repository. The source is Figure 1 of [Iandolo et al. (2019)](https://doi.org/10.1002/pssr.201800477). See `silicon/figure_provenance.json` for the accepted manuscript and `silicon/analysis/protocol.json` for the exact working-image hash, crop rectangles and simulation design. The PDF artwork and the numerical working montage are distinct inputs. Extracting a new screenshot from the article can change the grayscale ranks.

If you have the original analysis archive, use the local path to it.

```bash
python -m pip install -r requirements-optional.txt
python run.py images --archive /path/to/silicon.zip
python run.py test
```

Only three named, hash-checked image files are read from that archive. Alternatively, place `working_montage.png` in `silicon/source/` and omit the archive option. Figure 12 also needs `original_figure.png` and `Iandolo_Figure_1_original.pdf` in the same folder. The image run recomputes the observed filtrations, verifies the 390 retained detector peaks and uses the stored reference curves. To repeat the original scikit-image detection and compare the catalogs, run `python silicon/analysis/code/frozen_detector.py` after preparing the images.

```bash
python run.py full-images --workers 4
```

This last command uses the prepared local images. It regenerates disk configurations and pixel permutations, recalculates the entire test including D from its event curves, checks the results and redraws the figures. It uses 11,511 realizations per image and model and can take many hours. Allow several GB of temporary storage. The center cache, simulation files, generated plots and local images are ignored by Git.

## Numerical inputs and code

- `synthetic/code/` contains the spatial models, endpoint counts, simulation loop, diagnostics, plots and independent checks. The main seed is 20261116. The Normal reference uses 19,999 samples with seed 20261117.
- `silicon/analysis/code/` contains the disk and pixel filtrations, spatial models, tests and checks. The simulation seed is 20261111. For each panel and model, rows follow the order 512 pilot, 9,999 calibration and 1,000 evaluation draws.
- `silicon/reference/statistics.npz` uses keys such as `3_CSR` for six-count matrices and `3_CSR_primary` for D scores. Row zero is the observation. The rows that follow are simulations. The `_guarded` arrays contain inner-window disk CSR scores. The `_distances` arrays contain simulated minimum distances only. The extraction code is in `compact.py`.
- `silicon/analysis/tests/` contains geometric, statistical and seeded regression checks. Optional source-dependent checks use the same local files as the image analysis.

The numerical results in this repository accompany the paper. Please cite the paper when referring to the experiments and Iandolo et al. when discussing the microscopy data.
