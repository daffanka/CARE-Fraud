# CARE-Fraud: Calibrated Adaptive Resampling Ensemble for Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status](https://img.shields.io/badge/status-research--preview-orange.svg)](#)

> A six-stage end-to-end framework for extreme-imbalance fraud detection, featuring **DAOP-SMOTE** (a novel density-aware, overlap-pruned resampling operator) and an **IR-aware probability calibration** scheme.

This repository contains the full implementation, experiments, and reproducibility artifacts for the paper:

> **CARE-Fraud: A Calibrated Adaptive Resampling Ensemble Framework with Density-Aware Overlap Pruning for Extreme-Imbalance Fraud Detection**
> Muhammad Nauval Daffanka, Co-Author Name, Supervisor Name — Institut Teknologi Sepuluh Nopember (ITS)

📄 Full paper: [`paper/CARE_PAPER.pdf`](paper/CARE_PAPER.pdf)

---

## Table of Contents

- [Overview](#overview)
- [Framework Architecture](#framework-architecture)
- [Key Results](#key-results)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Usage](#usage)
- [Datasets](#datasets)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

---

## Overview

Financial fraud detection is a binary classification problem under extreme class imbalance, with imbalance ratios (IR) frequently exceeding 500:1 in production transaction streams. Most existing approaches treat resampling, classifier choice, and probability calibration as independent design choices, which leads to miscalibrated, jointly suboptimal pipelines.

**CARE-Fraud** unifies these stages into a single six-stage pipeline:

1. **Leakage-Safe Preprocessing** — 4-way temporal split (60/10/15/15), out-of-fold target encoding, robust scaling.
2. **DAOP-SMOTE Resampling** *(novel)* — RBF density-based overlap pruning + instance-hardness majority cleaning + adaptive minority synthesis (SMOTE / Borderline-SMOTE-2 / ADASYN), all jointly Optuna-tuned.
3. **Heterogeneous Stacking Ensemble** — XGBoost, LightGBM, CatBoost, Balanced Random Forest.
4. **OOF Meta-Learning** — logistic regression meta-learner on out-of-fold base predictions.
5. **IR-Aware Calibration** *(novel)* — adaptively switches between Platt scaling (IR > 500) and isotonic regression.
6. **Bayes Minimum Risk Thresholding** — cost-sensitive decision threshold selection.

## Framework Architecture

```
Raw Data
   │
   ▼
[1] Leakage-Safe Preprocessing  (temporal split, target encoding, scaling)
   │
   ▼
[2] DAOP-SMOTE Resampling       (RBF density pruning → hardness cleaning → adaptive synthesis)  ◄── Optuna
   │
   ▼
[3] Heterogeneous Stacking      (XGBoost + LightGBM + CatBoost + Balanced RF)  ◄── Optuna
   │
   ▼
[4] OOF Meta-Learner            (logistic regression on stacked OOF predictions)
   │
   ▼
[5] IR-Aware Calibration        (IR > 500 → Platt scaling · else → Isotonic regression)
   │
   ▼
[6] Bayes Minimum Risk Threshold  →  Fraud / Legitimate
```

## Key Results

Evaluated on four benchmark fraud datasets against twelve competitive baselines:

| Dataset | IR (train) | CARE-Fraud AP | Best Baseline AP | Result |
|---|---|---|---|---|
| Credit Card | 474:1 | **0.7748** | 0.7620 (CatBoost-Balanced) | **+1.7%**, best overall |
| IEEE-CIS | 29:1 | 0.4992 | 0.5174 (XGB-Scale-Pos-Wt.) | Competitive (rank 4/13) |
| PaySim | 522:1 | **1.0000** | 1.0000 (tie) | Tied for first |
| BankSim | 77:1 | 0.8429 | 0.8577 (XGB-vanilla) | Competitive (rank 8/13) |

- **Best average Friedman rank**: 3.62 / 13 (χ² = 23.26, p = 0.026)
- **48 pairwise Wilcoxon tests** (Holm–Bonferroni corrected): 13 significant wins, 0 significant losses
- Full statistical analysis: Wilcoxon signed-rank, Cliff's δ, Cohen's dz, Conover–Holm post-hoc, BCa bootstrap CIs

> ⚠️ Results are based on `n_seeds = 3`, which limits statistical power (see [Limitations](#limitations)). An extended `n_seeds = 30` evaluation is planned.

## Repository Structure

```
CARE-Fraud/
├── README.md                    ← you are here
├── LICENSE
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── CARE_Final.ipynb         ← full pipeline (data loading → training → evaluation → figures)
├── paper/
│   └── CARE_PAPER.pdf           ← full manuscript
└── results/                     ← generated artifacts (populated after running the notebook)
    ├── care_fraud_results_per_run.csv
    ├── care_fraud_summary.csv
    ├── care_fraud_paired_tests.csv
    ├── best_params_per_dataset.json
    └── environment_info.json
```

## Getting Started

### Prerequisites

- Python 3.13
- (Recommended) NVIDIA GPU with CUDA for XGBoost/CatBoost acceleration — the notebook falls back to CPU automatically
- ~8 GB RAM minimum (PaySim requires more due to dataset size after preprocessing)

### Installation

```bash
git clone https://github.com/<your-username>/CARE-Fraud.git
cd CARE-Fraud

python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### Datasets

Download the four public datasets from Kaggle and place them in a local `data/` folder (not tracked by git — see `.gitignore`):

| Dataset | Source |
|---|---|
| Credit Card | https://www.kaggle.com/mlg-ulb/creditcardfraud |
| IEEE-CIS | https://www.kaggle.com/c/ieee-fraud-detection |
| PaySim | https://www.kaggle.com/ealaxi/paysim1 |
| BankSim | https://www.kaggle.com/ntnu-testimon/banksim1 |

Update the dataset paths inside the notebook's configuration cell (`CAREConfig`, `CELL 2`) to point to your local files.

## Usage

1. Launch Jupyter:
   ```bash
   jupyter notebook notebooks/CARE_Final.ipynb
   ```
2. Run cells sequentially — each cell is self-contained and labeled (`CELL 1`, `CELL 2`, …) following the pipeline order.
3. Estimated runtime: ~6–12 hours per dataset on a single GPU (A100/V100/RTX 4090), longer on CPU.
4. Outputs (metrics, plots, SHAP values, trained artifacts) are saved automatically to the `results/` directory.

## Reproducibility

This project prioritizes full reproducibility:

- Fixed random seeds across all stochastic components (splits, resampling, classifier init, Optuna sampler)
- Optuna hyperparameter search uses a persistent SQLite backend for study continuation
- Exact dependency versions pinned in `requirements.txt`
- Environment metadata (`environment_info.json`) is logged automatically at runtime

## Limitations

- Results reported at `n_seeds = 3`; an extended evaluation at `n_seeds = 30` is planned for a future revision.
- CARE-Fraud incurs ~8–15× training overhead and ~4× inference overhead vs. a single XGBoost classifier.
- PaySim and BankSim are simulator-generated datasets and may not reflect real-world deployment difficulty.
- The IR > 500 calibration threshold was derived empirically and may need recalibration outside the studied IR range.

See Section 5.6 of the [paper](paper/CARE_PAPER.pdf) for the full discussion.

## Citation

If you use this work, please cite:

```bibtex
@article{daffanka2026carefraud,
  title   = {CARE-Fraud: A Calibrated Adaptive Resampling Ensemble Framework with
             Density-Aware Overlap Pruning for Extreme-Imbalance Fraud Detection},
  author  = {Daffanka, Muhammad Nauval and Co-Author Name and Supervisor Name},
  year    = {2026},
  institution = {Institut Teknologi Sepuluh Nopember (ITS)}
}
```

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

## Acknowledgments

Developed at the Department of Informatics, Institut Teknologi Sepuluh Nopember (ITS), Surabaya, Indonesia.
