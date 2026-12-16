# Experiment Evidence and Traceability

This document connects the main findings and experimental decisions in the final report to their supporting evidence and implementation.

| Claim or decision | Supporting evidence | Relevant code |
|---|---|---|
| Patient-level splits prevent data leakage | Audit and split summary | Data loading and audit scripts |
| The always-empty baseline provides a trivial reference | Empty baseline metrics | Baseline evaluation |
| The lightweight model uses fewer parameters and less computation | Main results and model comparison figures | Model definitions and analysis |
| The intermediate model achieves the best overall balance | Main results and paired bootstrap results | Training and evaluation |
| The lightweight model has greater seed-to-seed variability | Per-seed results | Experiment runner |
| Small lesions are harder to segment | Lesion-size subgroup metrics and figures | Subgroup analysis |
| Models exhibit different prediction failures | Prediction overlays and failure-case figures | Inference and analysis |
| Configurations and checkpoints support reproducibility | Saved configurations and model checkpoints | Training pipeline |

All reported results correspond to the saved experiment outputs. The final report provides detailed interpretation, comparisons, and limitations.
