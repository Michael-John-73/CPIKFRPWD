# H4 reproduction guide

## Environment and execution

Unpack the archive and enter the directory containing `README.md`. Use Python 3.11 or later. The replay and verifier use the standard library and run on CPU from the saved workbook.

```sh
python --version
python -I -B verify.py
python -I -B verify.py --output replay_results.json
```

On Windows, `py -3` can be used in place of `python`. Run the verifier before opening the workbook in a spreadsheet application. Re-saving the workbook may change numeric precision or the file checksum. If verification fails, extract a clean copy of the archive and run it again.

## Inputs

The workbook includes a Guide sheet and 13,056 data rows across the three data worksheets. It records the inputs to the analysis of two evaluation rosters, each with 30,000 unmarked iNaturalist photographs. The nominal FPR is 0.001, and there are 192 evaluation keys. Bingham and angular central Gaussian forecasts each use 32 original fit blocks.

| Worksheet | Rows | Interpretation |
| --- | ---: | --- |
| `counts` | 192 | Aggregate detections by key index for rosters V1 and V2 |
| `forecasts` | 12,288 | One row per model, fit block and key index. Nine forecast columns give predicted FPRs |
| `weights` | 576 | One row per model, fit block and rule. Columns give the prior, empirical rate, other-key mean and tail weights |

The workbook stores key and fit indices. Original key vectors, photographs, image identifiers, photographer identifiers and individual detection bits are outside the public package. The study workflow preview uses cropped CC0 photograph examples.

## How to interpret the output

- **Table 1 and Figure 2a.** Divide each count by 30,000 to obtain the observed key-specific FPR. MSE averages squared errors across 32 fit blocks and 192 keys per model and roster. The primary H4 gain is the MSE of B minus that of T1, also called C+. H4 requires a gain strictly greater than 0.00000001 FPR² in all four cells. The four point estimates and the shift-control MSEs are in `cells`. The plotted uncertainty bars require photographer-level resampling inputs. B0 is a descriptive constant 0.001 predictor.
- **Table 2 and Table 4.** The stored forecast rules also support paired MSE contrasts and top-20 inspection summaries. S uses a spherical tail, T pools empirical projections, and M uses monotone calibration. Suffix 0 omits the photographer penalty and suffix 1 applies it. Tiso uses the isotropic penalty, and Tshift shifts the continuous tail predictions across keys before refitting. The `zero_prior` field counts fits with exactly zero prior weight by rule and model.
- **Table 5 and Figure 3.** The inspection analysis orders keys by decreasing forecast and then increasing key ID. Budgets 111 and 133 are excluded for boundary ties. The `budgets` results report differences in detections found by the two ranked lists and total-count RMSE on the relevant lists. Among 189 eligible budgets, T1 found more detections on both rosters at 138 budgets. On the common binary lists it reduced total-count RMSE on both rosters at 8 budgets, and both outcomes improved together at 3 budgets. The lists are nested and share data.
- **Counts and excess detections.** `top20` counts positive image–key decisions, including cases in which several keys flagged the same image. Excess detections sum the positive part of the count minus 30 for each selected key.

The archive verifies the saved-forecast analysis for H4 and the descriptive inspections. It does not reconstruct detector decisions, refit the models, reproduce bootstrap intervals, or replay the earlier H1–H3 studies. The original study detector is identified by the [versioned upstream repository](https://github.com/facebookresearch/ssl_watermarking/tree/3e65334bd28ecbc66756f0179def9dc4c88a6acc). No detector weights or third-party source code are bundled.

## Citation and archive contents

Cite the software and data package using [CITATION.cff](../CITATION.cff). Version 1.0.0 is the first public reproducibility package for the stored H4 forecasts and counts. The release records the archive SHA-256 separately, and `SHA256SUMS` verifies each included file.
