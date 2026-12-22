# Continuous projections improve key-specific false-positive rate prediction for an image watermark detector

## Reproduction release v2.0.0

I provide the original decision replay for H1, H1-X, H2, H2-R and H3, as well as the complete executable H4 workflow from source photographs through detector features, calibration, evaluation and manuscript analyses.

| Starting point | Included inputs and code | What I reproduce |
|---|---|---|
| Historical packed detector events and frozen forecasts | Three 50,000-image rosters, exact key panels, forecasts, ranking orders, thresholds, hypothesis margins and the sample-size simulation | H1, H1-X and H2-R supported. H2 and H3 did not meet their respective margins. |
| Archived H4 feature and score arrays | 5,120 fit features, 9,000 calibration score vectors, evaluation event bits for V1 and V2, fit settings and reference predictions | Both directional priors, calibration, H4 decision, the split-specific gains and nine calibration rules. |
| Original H4 photographs | Frozen iNaturalist roster of 74,120 public object IDs, sizes, SHA-256, role/fold assignments, anonymous photographer group codes, keys, pinned detector sources and checkpoint download specifications | Image decoding, feature extraction, fixed-key detection, fit, evaluation and component intervals. I construct the official provider URL from each object ID and reuse verified local originals or retrieve the identical bytes. |
| Manuscript workbook and H4 replay inputs | Tables 1–5, Figure 1, numerical inputs and plotting code for Figures 2–3, registered H4 sensitivity data and component contrasts | Manuscript exhibits, the original sensitivity calculation and the separate evaluation- and calibration-photographer resampling. |

I store the SHA-256-checked numerical inputs as parts under [data/](data/). I use the same parts in the repository and Zenodo ZIP. After cloning or extracting the ZIP, I run the following in PowerShell with CPython 3.12.0. I document the GPU and full rerun in the [reproduction guide](docs/reproduction.md#full-reproduction) and record the checks in the [release verification](docs/verification.md).

```powershell
py -3.12 -B materialize_data.py
py -3.12 -m pip install -r historical/primary/requirements.txt
py -3.12 -B historical/primary/reproduce_primary.py --sizing --output replay/historical
py -3.12 -B verify.py
```

I record the 100.795 GB of original photograph files in the manifest. I retrieve the images from [iNaturalist Open Data](https://github.com/inaturalist/inaturalist-open-data) under their recorded CC BY or CC0 terms. I retrieve the pinned detector and checkpoint files from the [original distribution](https://github.com/facebookresearch/ssl_watermarking/tree/3e65334bd28ecbc66756f0179def9dc4c88a6acc). I include numeric group labels for resampling and omit personal author metadata.

I provide the H4 data and code for reproducing the manuscript's main tables and numerical plots. I compare binary calibration (B) with calibration that retains continuous projection scores (T1, also called C+) for one fixed zero-bit detector at a nominal false-positive rate (FPR) of 0.001. I use 9,000 calibration photographs, 192 evaluation keys and two evaluation rosters of 30,000 unmarked photographs each.

## Main results

I measure the gain as the MSE of B minus the MSE of T1. I obtain gains above the prespecified margin of 1 × 10⁻⁸ FPR² in all four model–roster cells, with relative MSE reductions of 15.29–15.85%. I find identical top-20 key sets for B and T1 in all 64 paired fits, while T1 increases the overprediction of the total for those keys by about ten detections on each roster.

### Figure 1. Study workflow

![Study workflow showing fitting, calibration and held-out evaluation](docs/assets/Figure_1.png)

I use the manuscript workflow illustration to show the four data roles, the three prediction rules and the separation of calibration from held-out scoring. [PDF](docs/assets/Figure_1.pdf)

### Figure 2. H4 gains and error components

![Paired H4 gains, the shifted control, and error decomposition](docs/assets/Figure_2.png)

I show the gain relative to B, the shifted control and the decomposition into key-specific deviations and mean error. I use the saved paired evaluation-photographer percentile endpoints for the interval marks. [PDF](docs/assets/Figure_2.pdf) · [Plot data](results/figure_2_data.csv)

### Figure 3. Inspection by budget

![Detection-count and workload error differences across inspection budgets](docs/assets/Figure_3.png)

I compare observed detections on each rule's own list and the total-count RMSE on the common B list. I retain gaps at budgets 111 and 133 because a cutoff is tied. [PDF](docs/assets/Figure_3.pdf) · [Plot data](results/figure_3_data.csv)

## Main tables

I report MSE and MSE differences in 10⁻⁸ FPR² for Tables 1–3A. I express the RMSEs in Tables 3A and 3C per 10,000 photographs. In Table 2, I use E and C to count the four cells whose saved evaluation and calibration percentile ranges exclude zero in the observed direction. In Table 5, I express total-count RMSE in detections. [Full table CSVs and Markdown](results/)

### Table 1. Prediction error on the two evaluation sets

| Model | Set | B0 MSE | B MSE | T1 MSE | Shifted MSE | Gain | Reduction (%) | Keys improved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bingham | V1 | 218.1910 | 14.8415 | 12.4885 | 14.8550 | 2.3529 | 15.85 | 118/192 |
| Bingham | V2 | 206.2228 | 11.8103 | 9.9994 | 11.7945 | 1.8109 | 15.33 | 124/192 |
| ACG | V1 | 218.1910 | 14.8355 | 12.4882 | 14.8486 | 2.3474 | 15.82 | 118/192 |
| ACG | V2 | 206.2228 | 11.8029 | 9.9977 | 11.7878 | 1.8052 | 15.29 | 124/192 |

### Table 2. Paired contrasts for scale, pooling and the photographer penalty

| Comparison | Contrast | Bingham V1 | Bingham V2 | ACG V1 | ACG V2 | E | C |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Binary reference | B-T1 | 2.3529 | 1.8109 | 2.3474 | 1.8052 | 4 | 4 |
| Binary reference | B-S1 | 2.0824 | 1.6351 | 2.0772 | 1.6296 | 4 | 4 |
| Binary reference | B-T0 | 3.2857 | 2.2520 | 3.2797 | 2.2447 | 4 | 4 |
| Binary reference | B-S0 | 2.8355 | 2.0145 | 2.8295 | 2.0071 | 4 | 4 |
| Tail estimate | S1-T1 | 0.2705 | 0.1758 | 0.2701 | 0.1756 | 4 | 4 |
| Tail estimate | S0-T0 | 0.4502 | 0.2375 | 0.4502 | 0.2375 | 4 | 2 |
| Regularization | T0-T1 | -0.9327 | -0.4411 | -0.9323 | -0.4395 | 2 | 0 |
| Regularization | Tiso-T1 | -0.4891 | -0.2659 | -0.4892 | -0.2650 | 4 | 2 |
| Regularization | S0-S1 | -0.7531 | -0.3794 | -0.7523 | -0.3775 | 2 | 0 |
| Regularization | M0-M1 | -1.0934 | -0.9363 | -1.0891 | -0.9317 | 4 | 2 |
| Other controls | M1-T1 | 1.3335 | 1.0000 | 1.3321 | 0.9982 | 4 | 4 |
| Other controls | M0-T0 | 1.1728 | 0.5048 | 1.1754 | 0.5060 | 0 | 0 |
| Other controls | Tshift-T1 | 2.3665 | 1.7951 | 2.3605 | 1.7901 | 4 | 4 |

### Table 3A. Prediction error within the top-20 set

| Model | Set | B MSE | T1 MSE | Reduction (%) | B RMSE | T1 RMSE | Gain share (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Bingham | V1 | 83.073 | 65.231 | 21.48 | 9.11 | 8.08 | 78.99 |
| Bingham | V2 | 50.163 | 38.689 | 22.87 | 7.08 | 6.22 | 66.00 |
| ACG | V1 | 83.040 | 65.231 | 21.45 | 9.11 | 8.08 | 79.03 |
| ACG | V2 | 50.128 | 38.680 | 22.84 | 7.08 | 6.22 | 66.06 |

### Table 3B. Missed exceedances across all eligible keys

| Model | Set | Eligible pairs | B missed pairs | T1 missed pairs | B keys missed | T1 keys missed |
| --- | --- | --- | --- | --- | --- | --- |
| Bingham | V1 | 1472 | 239 | 256 | 8/46 | 8/46 |
| Bingham | V2 | 1696 | 364 | 320 | 12/53 | 10/53 |
| ACG | V1 | 1472 | 239 | 254 | 8/46 | 8/46 |
| ACG | V2 | 1696 | 364 | 320 | 12/53 | 10/53 |

### Table 3C. Misses and prediction errors for selected Bingham keys

| Set | Key index | Events per 30,000 | B misses | T1 misses | B RMSE | T1 RMSE |
| --- | --- | --- | --- | --- | --- | --- |
| V1 | 168 | 33 | 15 | 32 | 0.996 | 1.002 |
| V2 | 9 | 32 | 12 | 0 | 0.664 | 0.085 |
| V2 | 21 | 40 | 32 | 0 | 4.363 | 2.854 |
| V1 | 152 | 467 | 0 | 0 | 3.682 | 3.558 |
| V2 | 152 | 449 | 0 | 0 | 2.318 | 2.442 |

### Table 4. Top-20 inspection with and without the photographer penalty

| Rule | MSE gain (%) | Same set | Reordered | Changed positions | V1 excess | V2 excess |
| --- | --- | --- | --- | --- | --- | --- |
| B | — | — | — | — | 1713 | 1688 |
| T1 | 15.29–15.85 | 64 | 64 | 11–14 | 1713 | 1688 |
| S1 | 13.81–14.03 | 64 | 64 | 10–14 | 1713 | 1688 |
| S0 | 17.01–19.11 | 0 | 64 | 14–16 | 1741 | 1724 |
| T0 | 19.02–22.14 | 0 | 64 | 15–16 | 1741 | 1724 |

### Table 5. Detections found and count forecast error by inspection budget

| Keys | Same set | V1 count difference | V2 count difference | V1 B RMSE | V1 T1 RMSE | V2 B RMSE | V2 T1 RMSE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 0/64 | +14.00 | -11.00 | 20.50 | 21.88 | 15.50 | 16.88 |
| 10 | 0/64 | +23.38 | +19.00 | 25.34 | 22.41 | 28.78 | 25.77 |
| 20 | 64/64 | 0.00 | 0.00 | 37.92 | 47.94 | 62.92 | 72.94 |
| 25 | 0/64 | +12.00 | +20.00 | 88.85 | 111.42 | 125.85 | 148.42 |
| 30 | 28/64 | -4.50 | -8.66 | 78.79 | 114.44 | 95.07 | 130.60 |

## Software I use and versions

I check the numeric results and regenerate the tables and plot data on CPU. I install the plotting packages when I want to draw Figures 2 and 3 from those data.

| Program or module | Verified version | How I use it |
| --- | --- | --- |
| Windows 11 (x64) | 10.0.26300 | I verified the archive in this environment. |
| CPython | 3.12.0 | I run the numeric replay, integrity checks, and table and plot-data export. |
| Python standard library | Included with CPython 3.12.0 | I read XLSX inputs with `zipfile` and `xml.etree.ElementTree`, check data with `hashlib`, and export results with `csv` and `json`. |
| pip | 23.2.1 | I use this installer to set up the optional plotting environment. |

### Plotting libraries

I install the following exact versions, including Matplotlib's dependencies, from [requirements-plot.txt](requirements-plot.txt).

| Package | Pinned version | How I use it |
| --- | --- | --- |
| `matplotlib` | `3.10.7` | I draw and export Figures 2 and 3. |
| `numpy` | `2.3.5` | I use Matplotlib's array and numerical backend. |
| `pillow` | `12.0.0` | I use the plotting stack's image input and output support. |
| `contourpy` | `1.3.3` | I retain the contour backend required by Matplotlib. |
| `cycler` | `0.12.1` | I retain the plotting style-cycle dependency. |
| `fonttools` | `4.62.1` | I retain the font-handling dependency for figure export. |
| `kiwisolver` | `1.5.0` | I retain the layout solver used by Matplotlib. |
| `packaging` | `25.0` | I retain the version utility required by the plotting stack. |
| `pyparsing` | `3.3.2` | I retain the parser required by Matplotlib. |
| `python-dateutil` | `2.9.0.post0` | I retain Matplotlib's date utility dependency. |
| `six` | `1.17.0` | I retain the compatibility dependency used by python-dateutil. |

### Recorded original image-scoring environment

I record this environment for the original experiment. I use the workbook for the CPU replay and the original-image manifest for the H4 GPU replay.

| Program, library, or hardware | Recorded version or specification | How I used it |
| --- | --- | --- |
| CPython | 3.12.0 | I used this interpreter for the original H4 run. |
| NumPy | 2.3.5 | I used this array library for the study calculations. |
| PyTorch | 2.7.1 | I used this framework for detector execution. |
| torchvision | 0.22.1 | I used this vision library in the detector environment. |
| NVIDIA CUDA | 12.8 | I used this GPU runtime. |
| NVIDIA GeForce RTX 5080 | 16 GB VRAM | I used this GPU for the original image scoring. |
| Pillow | 12.0.0 | I recorded this version in the later component analysis. |
| SciPy | 1.17.0 | I recorded this version in the later component analysis. |

## How I reproduce the exhibits

I use **Python 3.12.0** for the verified replay. I use only the Python standard library to check the data and regenerate the tables and plotted series.

```powershell
py -3.12 --version
py -3.12 -I -B verify.py
py -3.12 -B reproduction/export_manuscript.py --output replay/results
```

I use a separate environment with the pinned plotting dependencies to redraw Figures 2 and 3.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-plot.txt
.\.venv\Scripts\python.exe -B reproduction/render_figures.py --data replay/results --output replay/figures
```

I use the supplied Figure 1 as the static workflow illustration. In the [reproduction guide](docs/reproduction.md), I describe the worksheet schema, recorded software versions, exact settings, and the difference between replaying saved forecasts and rerunning the detector from source photographs.

## Files I use

| File or directory | Role |
| --- | --- |
| [Supplementary_Data_1.xlsx](reproduction/Supplementary_Data_1.xlsx) | Counts, nine forecast rules and fit weights |
| [Input interval summaries](reproduction/inputs/) | Recorded Figure 2 endpoints and Table 2 interval classifications |
| [H4 settings](reproduction/H4_settings.json) | Nominal FPR, threshold margin, calibration settings, folds and sample sizes |
| [Replay and figure source](reproduction/) | H4 replay, table and series exports, and figure rendering |
| [Expected outputs](results/) | Four H4 comparisons, 189 valid budgets, manuscript tables and figure series |
| [Exact plotting versions](requirements-plot.txt) | Verified version pins for optional plotting |
| [SHA256SUMS](SHA256SUMS) | Package checksums |

I release this reproduction package as **v2.0.0**. I start from the frozen forecasts, aggregate counts and archived interval endpoints. Image scoring, refitting from raw features and new photographer resampling require the original study inputs. [Scope and rights](LICENSE_STATUS.md)
