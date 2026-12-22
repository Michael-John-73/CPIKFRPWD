# How I reproduce H4 and its exhibits

## Full reproduction

I start from the package root and use `.\Run-Reproduction.ps1 -Mode Manuscript` for the offline workbook replay. The PowerShell launcher also reports the current time, progress, elapsed time and an estimated remaining time. The historical replay uses the archived event bits and frozen predictions as its inputs. The original H4 replay starts with the exact provider image bytes.

### Historical experiments and audit

I install [the CPU requirements](../historical/primary/requirements.txt) and run the primary replay. I optionally run the historical 24-scenario Monte Carlo sizing check and the archived follow-up audit.

```powershell
py -3.12 -B materialize_data.py
py -3.12 -m pip install -r historical/primary/requirements.txt
py -3.12 -B historical/primary/reproduce_primary.py --output replay/historical
py -3.12 -B historical/primary/reproduce_primary.py --sizing --output replay/historical_with_sizing
py -3.12 -B historical/followup/recount_followup.py
```

I obtain A/B/X per-key counts from the archived packed events in big-endian bit order, and I check each original, revised and external decision against its archived value. I preserve the revised H2-R key panel and decision separately from the original H2 test. I use the supplementary audit script to verify the separate 50,000-image archived follow-up.

### H4 environment and detector

I use CPython 3.12.0, an NVIDIA GeForce RTX 5080 with 16 GB dedicated VRAM, a driver supporting CUDA 12.8, and Git to obtain the pinned detector checkout. I install the exact GPU and scientific Python package versions below. I use the official PyTorch CUDA 12.8 wheel index for the two GPU packages and record the full direct and transitive requirements in [requirements.txt](../h4/inputs/requirements.txt). I keep TF32 disabled through the original score and fit code.

```powershell
py -3.12 -m venv .venv
$python = (Resolve-Path .venv/Scripts/python.exe).Path
& $python -m pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r h4/inputs/requirements.txt
& $python -B materialize_data.py
```

| Program or library | Pinned version or setting |
|---|---|
| CPython | 3.12.0 |
| PyTorch / torchvision | 2.7.1+cu128 / 0.22.1+cu128 |
| CUDA wheel runtime | 12.8 |
| NumPy / SciPy / Pillow | 2.3.5 / 1.17.0 / 12.0.0 |
| Git | A version that supports clone and detached checkout |
| Detector source | Commit `3e65334bd28ecbc66756f0179def9dc4c88a6acc` |
| Initial encoder / whitening checkpoint | `dino_r50_plus.pth` / `out2048_yfcc_orig.pth`, both pinned by SHA-256 |
| H4 detector and calibration | Nominal FPR 0.001, 192 keys, rank 8, 5 photographer folds, λ=0.016, fourth moment, exponent 1.2 |
| Plotting | Matplotlib 3.10.7, with the pinned stack in [requirements-plot.txt](../requirements-plot.txt) |

### H4 numerical refit and intervals from archived arrays

```powershell
.\Run-Reproduction.ps1 -Python $python -Mode H4Stored
.\Run-Reproduction.ps1 -Python $python -Mode H4Intervals
& $python -B h4/y09/replay_h4_y09.py
```

I fit Bingham and ACG to all 32 × 160 archived fit vectors, compute the nine calibration rules from 9,000 archived continuous score vectors, and open the V1 and V2 event arrays for evaluation only after writing the new forecast file. I compare both 192-key tables and all four improvements against the archived values. I also regenerate the 100 calibration-photographer refits and the 2,000 evaluation-photographer draws per view, checking archived paired contrasts and intervals. I use the Y09 script for the separate prespecified sensitivity checks.

### H4 from the source photographs

I set `$data` to a writable directory with enough free space for the 100.795 GB of original photos if I need to download them. The original files are under `iNaturalist/H4_candidates/original` inside that directory. I can set `$assets` to an existing project root containing `vendor/ssl_watermarking` and `weights`. I add `-Download` only to obtain missing assets from the original providers. I check image sizes before offline extraction, and the extractor verifies each image SHA-256 before decoding it. The downloader verifies the byte count and SHA-256 of all restored images. If an original is unavailable or altered, I stop and retain its identity in the preparation or extraction report.

```powershell
$data = 'D:/RCE/DATA'
$assets = $PWD.Path
# I add -Download when I need to retrieve the exact originals or pinned weights.
.\Run-Reproduction.ps1 -Python $python -Mode H4Spot -DataRoot $data -AssetRoot $assets
& $python -B h4/raw/verify_raw.py --destination h4/raw/replay_spot
.\Run-Reproduction.ps1 -Python $python -Mode H4Full -DataRoot $data -AssetRoot $assets
& $python -B h4/raw/verify_raw.py --destination h4/raw/replay --full
```

I use `H4Spot` for 2,016 photographs covering fit, calibration and both evaluation rosters. I use `H4Full` for the 74,120-photo reconstruction, all four H4 cells and the component intervals. I use `H4Inventory` to check the original files without running the detector. I pause image verification or extraction by creating `h4/raw/STOP`. I remove the file and rerun the same command to reuse verified images and committed extraction chunks. I keep spot and full extraction receipts in separate folders. If a runtime or SHA-256 check fails, I inspect the failure and restore the exact inputs or use a compatible runtime before resuming.

I save the original-role comparison hashes in [array_hashes.json](../h4/raw/array_hashes.json), the acquisition and evaluation settings in [protocol.json](../h4/inputs/protocol.json), and the verified numerical results under `h4/refit_stored` or `h4/refit_raw`. I define the captured data roles by the supplied manifests rather than by directory enumeration.

## 1. Environment

I verified the release in a newly extracted directory on Windows 11 with **CPython 3.12.0**. I use the Python standard library for the numeric replay, CSV tables, and plot series. I need no pip installation for those steps. I use Matplotlib **3.10.7**, NumPy **2.3.5**, and Pillow **12.0.0** for the optional plotting environment. I list every plotting dependency, its tested version and its role in the [README software tables](../README.md#software-i-use-and-versions). I install the pinned versions from [requirements-plot.txt](../requirements-plot.txt).

For the original image scoring I used Python 3.12.0, NumPy 2.3.5, PyTorch 2.7.1, torchvision 0.22.1 and CUDA 12.8 on an RTX 5080. Those versions document the original run. I provide both the workbook replay on CPU and the original-image workflow described above.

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
