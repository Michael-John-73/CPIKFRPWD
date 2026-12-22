# Reproduction verification

I extracted v2.0.0 into a clean directory, verified the release checksums and materialized all 252 data files. I used Windows, CPython 3.12.0, NumPy 2.3.5, SciPy 1.17.0 and an RTX 5080 running PyTorch 2.7.1+cu128 and torchvision 0.22.1+cu128 for the GPU checks.

| Check | Observed result |
|---|---|
| Historical events and sealed forecasts | I reproduced all five decisions and the 24 Monte Carlo sizing scenarios. H1, H1-X and H2-R met their criteria. H2 and H3 did not meet their criteria. |
| H4 refit and independent evaluation | I rebuilt 32 fit blocks and nine calibration rules. I recounted 384 key totals and 11,520,000 image–key decisions across V1 and V2. The registered H4 decision and all four gains matched. |
| H4 sensitivity and intervals | I reproduced the registered Y09 sensitivity replay and verified 52 component contrasts using 100 calibration-photographer refits and 2,000 evaluation-photographer draws per view. |
| H4 original images | I verified local existence and byte sizes for all 74,120 images. I independently verified SHA-256 and feature, ratio and event-array matches on all six sampled chunks covering 2,016 original photographs. I leave the 74,120-image end-to-end GPU execution as the full replay command. |
| Manuscript exhibits | I regenerated all seven table panels and two numerical figure series, including 189 eligible inspection budgets. |

I record the registered MSE improvement in FPR² below. The prespecified cutoff was 1 × 10⁻⁸.

| Model | V1 | V2 |
|---|---:|---:|
| Bingham | 2.35294063411 × 10⁻⁸ | 1.81090068467 × 10⁻⁸ |
| ACG | 2.34735349408 × 10⁻⁸ | 1.80521121860 × 10⁻⁸ |

I checked manifests, numeric arrays, document metadata and image metadata for publication. I use public dataset object identifiers and archive-local group codes for reproducibility.
