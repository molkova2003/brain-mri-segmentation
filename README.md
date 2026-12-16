# Brain MRI Segmentation: U-Net Capacity and Computational Efficiency

An experimental deep learning study investigating the trade-off between model capacity, segmentation accuracy, and computational efficiency on the LGG Brain MRI dataset.

## Research Question

Can a smaller U-Net achieve comparable segmentation performance to a standard-capacity U-Net while substantially reducing computational cost?

Three U-Net architectures were evaluated under matched experimental conditions, varying only their feature-channel widths.

## Key Results

| Model | Parameters | Positive-Slice Dice | Patient-Level Dice | Training Time |
|---|---:|---:|---:|---:|
| Lightweight U-Net | 1.94M | 0.737 | 0.709 | 7.0 min |
| Intermediate U-Net | 7.76M | **0.750** | **0.743** | 18.2 min |
| Standard U-Net | 31.04M | 0.734 | 0.730 | 45.7 min |

The intermediate U-Net achieved the highest average segmentation performance while using 75% fewer parameters than the standard U-Net.

![Model capacity versus segmentation performance](evidence/figures/capacity_vs_performance.png)

### Statistical Analysis

Paired patient-level bootstrap confidence intervals were used to evaluate model differences against a prespecified non-inferiority margin of 0.03.

- Intermediate versus standard: mean Dice difference of +0.012, with a 95% confidence interval of [-0.010, 0.037].
- Lightweight versus standard: mean Dice difference of -0.021, with a 95% confidence interval of [-0.065, 0.015].

The intermediate model satisfied the non-inferiority criterion, while the lightweight model did not.

## Dataset

The study uses the LGG Brain MRI Segmentation dataset, containing 3,929 image-mask pairs from 110 patients.

| Partition | Patients | Images |
|---|---:|---:|
| Training | 77 | 2,763 |
| Validation | 17 | 598 |
| Test | 16 | 568 |

Patient-disjoint partitions prevent information leakage between training, validation, and test sets.

Approximately 65% of slices have empty masks, motivating the use of positive-slice Dice as the primary evaluation metric.

Dataset: https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation

## Methodology

- Data auditing and class imbalance analysis
- Training-only channel normalization
- Binary semantic segmentation using 2D U-Net
- Binary cross-entropy combined with soft Dice loss
- Adam optimization and mixed-precision training
- Validation-based hyperparameter and checkpoint selection
- Multi-seed experiments
- Patient-level bootstrap confidence intervals
- Lesion-size subgroup analysis
- Computational efficiency benchmarking

## Model Architectures

| Model | Feature Channels |
|---|---|
| Lightweight | 16, 32, 64, 128 |
| Intermediate | 32, 64, 128, 256 |
| Standard | 64, 128, 256, 512 |

All models share the same underlying architecture and training protocol.

## Technology Stack

- Python
- PyTorch
- NumPy
- pandas
- Matplotlib
- Pillow
- CUDA GPU computing

## Repository Structure

    brain-mri-segmentation/
    ├── code/
    │   ├── mri_seg/          # Models, data pipeline, training, evaluation
    │   ├── tests/            # Metric unit tests
    │   ├── audit.py
    │   ├── analyze.py
    │   ├── make_overlays.py
    │   ├── run_experiments.py
    │   ├── run_kaggle_full.ipynb
    │   └── requirements.txt
    ├── evidence/
    │   ├── audit/
    │   ├── configs/
    │   ├── figures/
    │   ├── metrics/
    │   └── training/
    └── README.md

## Reproducing the Experiments

Install dependencies from the code directory:

    cd code
    python -m pip install -r requirements.txt

Obtain the dataset and prepare the patient-disjoint training, validation, and testing manifests.

Run the data audit:

    python audit.py --data-root DATA_ROOT --cache-dir CACHE --out audit

Run a reduced experiment to verify the pipeline:

    python run_experiments.py --stage all --quick --data-root DATA_ROOT --cache-dir CACHE --out smoke

Run the full experiment:

    python run_experiments.py --stage all --data-root DATA_ROOT --cache-dir CACHE --out results_root

Replace DATA_ROOT and CACHE with the appropriate local paths.

Raw datasets and trained model checkpoints are not included in the repository. The course-provided patient split is needed to reproduce the exact reported results.

## Limitations

- Evaluation was limited to 16 held-out patients.
- Three training seeds provide limited evidence about model stability.
- Small lesions remained challenging across all architectures.
- Training times depend on shared cloud GPU resources.
- Results are exploratory and do not establish clinical validity.

## Research Report

[Lightweight Versus Standard 2D U-Net — Full Report](Lightweight%20Versus%20Standard%202D%20U-Net.pdf)

## Provenance

This project was completed as part of graduate machine learning coursework at Georgia State University.

The U-Net implementation follows the standard architecture description without pretrained weights. Code development was assisted by Claude AI.

**Author:** Daria Molkova
