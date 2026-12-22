# Continuous projections improve key-specific false-positive rate prediction for an image watermark detector

This package accompanies the manuscript by Hyeong Gyun Yun and Hye Young Kim. It reproduces the H4 comparison from stored forecasts and aggregate detection counts for unmarked iNaturalist photographs.

![Study workflow showing model fitting, calibration, and held-out evaluation](docs/assets/study_workflow.png)

## What the study found

The study tested one fixed zero-bit detector at nominal FPR 0.001. Both rules used the same 9,000 calibration photographs. The evaluation used 192 keys and two rosters of 30,000 photographs each.

| Primary comparison | Gain on V1 | Gain on V2 |
| --- | ---: | ---: |
| Bingham | 2.3529 | 1.8109 |
| Angular central Gaussian | 2.3474 | 1.8052 |

Gains are the binary rule's MSE minus the augmented rule's MSE, in units of 10⁻⁸ FPR². All four gains exceeded the prespecified margin of 1 in these units. The relative MSE reduction was 15.29–15.85%. In the descriptive top-20 audit, the rules selected identical sets across all 64 paired fits. The augmented forecasts increased the overprediction of the total for those selected keys by about ten detections on each roster.

## Reproduce the results

Use Python 3.11 or later. All code runs with the Python standard library.

```sh
python -I -B verify.py
python -I -B reproduction/Supplementary_Code_1.py
```

The first command checks the package files and all 189 eligible budgets against the saved reference output. The second prints a compact JSON result with five example budgets. To write the complete output to disk, run `python -I -B verify.py --output replay_results.json`.

## Files

| Location | Contents |
| --- | --- |
| [reproduction/](reproduction/README.md) | The original supplementary Python script and the unmodified input workbook |
| [docs/reproduction.md](docs/reproduction.md) | Environment, study design, worksheet schema, calculation, and scope |
| [results/expected_h4.json](results/expected_h4.json) | Reference output for all four H4 cells, five top-20 lists, and 189 eligible budgets |
| [SHA256SUMS](SHA256SUMS) | File checksums |
| [CITATION.cff](CITATION.cff) | Package citation and version |

The replay begins with fixed predictions and aggregate counts. Image encoding, model fitting, raw event reconstruction, and photographer resampling require separate inputs. H1–H3 and the later exploratory studies are outside this package.

For a citation, use the author and version information in [CITATION.cff](CITATION.cff). The [GitHub repository](https://github.com/Michael-John-73/CPIKFRPWD) provides the same reproducibility files.
