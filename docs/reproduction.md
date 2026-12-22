# How I reproduce H4 and its exhibits

## 1. Environment

I verified the release in a newly extracted directory on Windows 11 with **CPython 3.12.0**. I use the Python standard library for the numeric replay, CSV tables, and plot series. I need no pip installation for those steps. I use Matplotlib **3.10.7**, NumPy **2.3.5**, and Pillow **12.0.0** for the optional plotting environment. I list every plotting dependency, its tested version and its role in the [README software tables](../README.md#software-i-use-and-versions). I install the pinned versions from [requirements-plot.txt](../requirements-plot.txt).

For the original image scoring I used Python 3.12.0, NumPy 2.3.5, PyTorch 2.7.1, torchvision 0.22.1 and CUDA 12.8 on an RTX 5080. Those versions document the original run. My public replay reads fixed forecasts, counts, and interval summaries on CPU.

## 2. Run the replay

I start in the directory containing `README.md` and verify that the workbook remains alongside the original supplementary script. I retain the published decimal values by keeping the supplied workbook unmodified.

### Windows PowerShell

```powershell
py -3.12 -I -B verify.py
py -3.12 -B reproduction/export_manuscript.py --output replay/results
```

For optional plotting, I create a separate environment.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-plot.txt
.\.venv\Scripts\python.exe -B reproduction/render_figures.py --data replay/results --output replay/figures
```

### POSIX shell

```sh
python3.12 -I -B verify.py
python3.12 -B reproduction/export_manuscript.py --output replay/results
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-plot.txt
.venv/bin/python -B reproduction/render_figures.py --data replay/results --output replay/figures
```

I use `python -I -B verify.py --output replay_results.json` when I need all 189 inspection budgets in a standalone JSON file. I use `python -I -B reproduction/Supplementary_Code_1.py` for the shorter output with five example budgets. I write the optional output to a new filename to preserve existing results.

## 3. Inputs and settings

I use the workbook's Guide sheet and these three data worksheets.

| Worksheet | Data rows | What I use |
| --- | ---: | --- |
| `counts` | 192 | Aggregate detections indexed by key and roster |
| `forecasts` | 12,288 | Rates for nine rules for each model, fit block and key index |
| `weights` | 576 | Four mixture weights for each model, block and rule |

I use 32 fit blocks per model, 160 fit photographs per block, 9,000 calibration photographs in five folds, and two evaluation rosters of 30,000 photographs each. I use a nominal FPR of 0.001, the fourth moment to estimate scale, a scale-ratio exponent of 1.2 and a photographer penalty weight of 0.016. I compare B and T1 with a strict H4 margin of 10⁻⁸ FPR² in each cell. I record these settings and the inspection tie exclusions in [H4_settings.json](../reproduction/H4_settings.json).

I provide two saved interval summaries. For Figure 2 I use the percentile endpoints recorded from the original 2,000 evaluation-photographer resamples. For the E and C columns in Table 2 I use the saved percentile endpoints for separate evaluation resampling and 100 calibration refits. I supply the endpoints only. New resampling, feature extraction, model refits and image-level rescoring require the original restricted inputs.

## 4. Check the outputs

I regenerate Table 1, Table 2, Table 3A–C, Table 4, Table 5, and the numerical series for Figures 2 and 3. I keep both the original manuscript artwork and the saved series. I display Figure 1 as a fixed workflow illustration with four crops from the study. I use the replot command for the numerical figures; the regenerated figures can differ slightly in typography or layout.

I verify all release checksums, all four H4 comparisons, the full 189-budget output, and every table and plot-series CSV in [results](../results/). I retain the strict inequality for H4, exclude budgets 111 and 133 for boundary ties, and use increasing key index to break any remaining rank ties. I compute Table 5's error for the sum of detections on a common binary list. I compute discovery differences on each rule's own list.
