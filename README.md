# Trustworthy Privacy-Preserving Federated Learning for Alzheimer's Disease Prediction Using Clinical Data with Differential Privacy, Federated Explainability, Fairness, and Robustness Evaluation

Concise description: Research code and notebooks that implement a federated-learning pipeline for Alzheimer's disease prediction on structured clinical data, demonstrating federated training (FedAvg / FedProx / Scaffold / FedBN), differential-privacy extensions (Gaussian mechanism), checkpointed SHAP-based explainability via surrogate models, and cross-dataset generalisation evaluation (OASIS-1). The repository primarily provides Jupyter notebook(s) that orchestrate data preprocessing, simulated clients, FL training, DP experiments and explainability analyses.

[![Python](https://img.shields.io/badge/Python-%3E%3D3.8-blue)](https://www.python.org/)
[![Federated Learning](https://img.shields.io/badge/Federated%20Learning-implemented-orange)](#methodology)
[![Differential Privacy](https://img.shields.io/badge/Differential%20Privacy-Gaussian%20Mechanism-red)](#differential-privacy)
[![Explainable AI](https://img.shields.io/badge/Explainable%20AI-SHAP-yellow)](#federated-explainability)
[![Robustness](https://img.shields.io/badge/Robustness-Cross--dataset%20eval-green)](#robustness-evaluation)
[![Alzheimer's Disease](https://img.shields.io/badge/Alzheimer%27s%20Disease-Clinical%20Data-purple)](#dataset)
[![Research](https://img.shields.io/badge/Research-Reproducible-lightgrey)](#reproducibility)

---

Table of contents
- Overview
- Research motivation
- Key contributions (what is actually implemented)
- Framework architecture (conceptual)
- Methodology (detailed; code-derived)
- Federated learning configuration (values from code)
- Differential privacy (implemented mechanism & accounting)
- Federated explainability (SHAP surrogate approach)
- Fairness evaluation (status)
- Robustness evaluation (experiments implemented)
- Dataset
- Experimental setup (code-derived)
- Evaluation metrics (computed by code)
- Results (what the code saves; no fabricated numeric claims)
- Repository structure (current)
- Recommended repository structure (suggested)
- Installation
- Usage
- Reproducibility
- Authors
- Citation (BibTeX template)
- Data availability
- Contact
- Research disclaimer

---

## Overview

Alzheimer's disease prediction from structured clinical data is a sensitive task because patient records are private. Centralized model training requires pooling data and raises privacy and governance concerns for patient data. Federated learning (FL) enables collaborative model training where raw data remain local to each institution; when combined with differential privacy (DP) and explainability, FL can be evaluated for privacy–utility trade-offs and trustworthy behaviour. This repository contains the code and notebook cells (primary notebook: alzheimers_FL_sections_1_20_30 (2).ipynb) implementing a simulated FL pipeline on a public Alzheimer’s dataset (Kaggle), including:

- Federated training paths (sklearn MLP + PyTorch FedBN)
- DP-FL (Gaussian mechanism added at the server after aggregation)
- SHAP-based feature-stability analysis using surrogate models
- Cross-dataset validation on OASIS-1 (zero-shot transfer evaluation)

All claims in this README reflect the code present in the repository (not the paper or external claims).

---

## Research motivation

Conventional centralized machine-learning pipelines collect and process raw clinical records in one place, which raises privacy, legal, and ethical concerns for patient data. Federated learning allows multiple institutions to collaboratively train models by exchanging model updates (weights/gradients) rather than raw records, reducing the need to share identifiable data. However, FL alone does not guarantee formal privacy — noise addition and clipping with a privacy accountant are needed for quantified privacy guarantees. Moreover, explainability, fairness checks, and robustness evaluation are required to make clinical ML trustworthy; this repository demonstrates practical components to evaluate those aspects on structured clinical features.

---

## Key contributions (implemented in this repository)

The following contributions are present in the code and notebooks in this repository. I list only features that are implemented in the codebase:

- Federated learning pipeline:
  - FedAvg, FedProx, and Scaffold training using a sklearn MLP pipeline.
  - FedBN implemented in PyTorch with proper BatchNorm1d layers (per-client BN statistics, skipped in aggregation).
- Differential-privacy extension:
  - Gaussian mechanism (server-side noise addition post-aggregation).
  - Gradient (update) L2 clipping (clip norm = 1.0 as configured).
  - A simple analytical privacy accounting (per-round composition used in the notebook).
  - Several DP configurations (ε = 10, 5, 1) provided in DP_CONFIGS.
- Federated explainability:
  - SHAP-based feature stability analysis across saved FL round checkpoints.
  - Uses surrogate XGBoost (teacher–student approach) to get TreeExplainer-compatible SHAP values from MLP/FL predictions.
- Cross-dataset generalisation (robustness) evaluation:
  - Zero-shot transfer evaluation of trained models (centralized and federated) on OASIS-1 clinical dataset (if OASIS data available locally).
- Code reliability fixes:
  - Corrected local_train implementation to properly initialize model architectures and inject global weights before local training.
  - Round-level checkpoint saving for downstream SHAP stability analysis.
  - Utilities to save/load PyTorch FedBN checkpoints and wrap a PyTorch state dict in a thin sklearn-like wrapper for evaluation.

Not implemented in source files inspected (or not clearly present):
- A dedicated fairness module or explicit calculation of fairness metrics (demographic parity, equal opportunity, equalized odds, disparate impact) is not found in the inspected scripts. If fairness-analysis cells appear in the notebook they were not present as standalone modules in the repository root.
- Adversarial/poisoning robustness experiments (no explicit poisoning or adversarial attack code discovered in the root scripts).
- A requirements.txt or environment specification file is not present in the root (see Installation section).

---

## Framework architecture (conceptual — matches the code)

The implemented conceptual workflow in the notebooks follows this pipeline (Mermaid diagram supported on GitHub):

```mermaid
flowchart TD
  A[Alzheimer's Kaggle Dataset] --> B[Data Preprocessing & Feature Selection]
  B --> C[Client Partitioning (CLIENT_DATA dict)]
  C --> D[Local Training]
  D --> E[Federated Aggregation (FedAvg / FedProx / Scaffold)]
  E --> F[Global Model]
  E --> G[DP module (optional): Clip updates → Add Gaussian noise at server]
  F --> H[Checkpointing (round-level saved models)]
  H --> I[SHAP surrogate explainability (per-checkpoint)]
  F --> J[Evaluation on Kaggle test set]
  F --> K[Cross-dataset validation (OASIS-1)]
  I & J & K --> L[Trustworthy AI assessment (privacy-utility, explainability, generalisation)]
```

Notes:
- FedBN uses a PyTorch path: local training and aggregation skip batch-norm parameter aggregation so each client retains BN stats (implemented as run_fl_training_torch and fedbn_aggregate).
- DP-FL runs are variants of FedAvg where aggregated weights are clipped (client-side deltas) and Gaussian noise is added server-side (implemented in run_dp_fl_training).
- SHAP analysis uses surrogate XGBoost trained on model soft labels to enable TreeExplainer SHAP.

---

## Methodology — code-derived details

Below are subsections corresponding to the notebook implementation and helper scripts.

### Dataset
- Dataset referenced in the notebook: "Alzheimer's Disease Dataset" (Kaggle).
- Kaggle URL used in documentation/code: https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset
- The OASIS-1 cross-dataset CSV (oasis_cross-sectional.csv) is used for zero-shot transfer analysis if provided locally; the notebook contains code to download an academic mirror if not present locally.

### Data preprocessing
- Preprocessing and feature selection occur in the notebook; the code expects matrices such as X_TRAIN, Y_TEST, SELECTED_FEATURES and constructs a FINAL_SCALER for scaling.
- OASIS-1 features are mapped to the kaggle-selected features (Age, MMSE, Gender, EducationLevel) and missing features are imputed using the training-set median as implemented in the OASIS preparation cell.

### Federated data simulation / Client partitioning
- CLIENT_DATA is a dictionary in the notebook that holds per-client data partitions (X, y) and is used by the training loop to simulate clients. The number and names of clients are determined by how CLIENT_DATA is populated in the notebook.

### Local model training
- Two local-training paths:
  - sklearn MLPClassifier (hidden_layer_sizes=(128,64,32); activation='relu'; solver='adam') used for FedAvg, FedProx, Scaffold.
  - PyTorch FedMLP (FedBN) with explicit BatchNorm1d layers, architecture: Linear(128) → BN → ReLU → Dropout → Linear(64) → BN → ReLU → Dropout → Linear(32) → BN → ReLU → Linear(1) → Sigmoid; optimizer=Adam; loss=BCELoss; lr configurable (default used in code 1e-3).
- local_train corrected implementation ensures architecture initialization, injection of global weights prior to training, and optionally applies FedProx proximal update or Scaffold control variate corrections.

### Federated aggregation
- Aggregation method: weighted averaging (FedAvg) implemented via fedavg_aggregate in the notebook.
- FedBN aggregation implemented for PyTorch FedMLP where BatchNorm parameters are excluded from aggregation (fedbn_aggregate).

### Differential privacy
- Implementation: Gaussian mechanism applied at the server after aggregation (server-side noise addition).
- Clipping: L2 clipping of per-client weight-update deltas via clip_weights(weights, clip_norm).
- Clip norm: configured at 1.0 in DP_CONFIGS in the code.
- Noise computation: compute_gaussian_sigma(epsilon, delta, sensitivity, n_rounds) uses the analytical Gaussian mechanism formula σ = sensitivity × sqrt(2 × ln(1.25/δ)) / eps_per_round, where eps_per_round = ε / sqrt(T) to account for composition in a simplified manner. The code remarks that a tighter accountant (RDP/moments accountant) would be preferred.
- Noise application: add_gaussian_noise aggregates weights then adds Gaussian noise scaled by sigma / n_clients (server adds noise after averaging).
- Privacy accounting: the notebook uses a simple composition rule (ε spent increments by ε/√T per round and cumulative ε_spent is tracked). The notebook explicitly states this is a conservative/analytical bound and recommends tighter accounting (RDP/Moments Accountant) for formal guarantees.
- Client-level vs sample-level DP: The implementation performs client-level clipping and server-side noise addition after aggregation. The notebook states the mechanism as DP-FL with Gaussian noise; the code implements clipping of per-client updates (sensitivity control) and server noise, which is consistent with client-level DP-style protection. However: do not treat this as a formal proof of (ε,δ)-DP without running a proper accountant (RDP/Moments accountant). The code itself produces ε_spent estimates using the simplified composition described above (see privacy analysis section added in the notebook).

Important limitations (stated in code and here):
- The privacy accounting in the code uses simple analytical composition; it is not the tightest available method.
- The repository does not claim any formal, rigorously proven ε,δ pair beyond the computed conservative estimates in the notebook.
- Use RDP/Moments Accountant for production-level claims.

### Global model evaluation
- evaluate_global (sklearn path) and evaluate_torch functions compute Accuracy, F1, ROC-AUC, Recall, PR-AUC (average precision). The notebook logs these metrics per round and stores histories as DataFrames.

### Federated explainability
- Implemented approach:
  - Save FL global-model checkpoints at specified rounds (default checkpoint rounds: {5,10,15,20,25,30}) into saved_models/.
  - For each checkpoint, create a surrogate XGBoost classifier on a client's feature data (in the code they use the "Urban" client as an example).
  - Generate SHAP values using shap.TreeExplainer on the surrogate XGBoost, compute mean absolute SHAP per feature, and track stability across rounds.
  - Plots are saved to saved_plots/, e.g., s24_shap_stability_real.png.
- Explanation level:
  - Surrogate SHAP analyses are local to client data (e.g., Urban client) and concern the FL global model's predictions on that client's features. This is best described as surrogate-based, client-level explainability across rounds rather than a federated aggregation of explanations.

### Fairness evaluation
- In the code files inspected (root scripts), explicit fairness metrics computation (demographic parity, equal opportunity, equalized odds, disparate impact) is not present as a standalone implemented module. If fairness-analysis cells are present in the notebook they are not exposed as separate scripts in the repository root. Therefore: fairness evaluation is not explicitly implemented in the root scripts inspected.

### Robustness evaluation
- Cross-dataset robustness: OASIS-1 zero-shot transfer is implemented (maps features, scales using FINAL_SCALER, runs predictions and records metrics such as AUC, F1, Recall, Specificity, Accuracy, MCC; results saved to saved_reports/cross_dataset_oasis1.csv).
- DP privacy-utility experiments: DP-FL runs across multiple ε values and plots privacy-utility tradeoffs (AUC convergence plots; saved as saved_plots/s29_5_privacy_analysis.png).
- SHAP stability across FL rounds (stability of feature importance as training proceeds) — can be considered robustness of explanations over training.

Not implemented (in root scripts inspected):
- Explicit adversarial robustness, poisoning experiments, or client dropout simulations (unless present inside the main notebook cells not exposed as root scripts).

---

## Federated learning configuration (values found in code)

| Parameter | Configuration / Notes |
|---|---|
| Number of clients | Determined by CLIENT_DATA dict in notebook (user-defined partitioning) |
| Communication rounds (N_ROUNDS) | 30 (see run loop and N_ROUNDS = 30 in code) |
| Local epochs | LOCAL_EPOCHS = 3 (sklearn path) |
| Aggregation method | FedAvg (weighted average). FedBN uses special aggregation excluding BN params. |
| Algorithms implemented | FedAvg, FedProx (mu=0.01), Scaffold, FedBN (PyTorch FedMLP — local BN stats) |
| Model (sklearn) | MLPClassifier: hidden_layer_sizes=(128,64,32), activation=relu, solver=adam |
| Model (PyTorch FedBN) | FedMLP (128→64→32, BatchNorm1d layers, Dropout) |
| Optimizer (PyTorch local) | Adam (lr default=1e-3 in local_train_torch) |
| FedProx µ | 0.01 (FedProx configured in FL_CONFIGS) |
| Checkpoint rounds | Default {5, 10, 15, 20, 25, 30} (configurable) |
| Surrogate model for SHAP | XGBoostClassifier (n_estimators=80, max_depth=4) |

---

## Differential privacy (implemented mechanism and accounting)

Implemented privacy mechanism and related choices (as present in DP-FL scripts):

- Mechanism: Gaussian mechanism applied to aggregated weights at the server (add_gaussian_noise).
- Clipping strategy: L2 clipping of per-client weight-update delta via clip_weights; clip_norm in DP_CONFIGS is 1.0.
- Noise multiplier / sigma: computed via compute_gaussian_sigma(epsilon, delta, sensitivity, n_rounds) using σ = sensitivity × sqrt(2 × ln(1.25/δ)) / (ε/√T) (simple composition scaling); stored in DP_CONFIGS after computation.
- Example DP configurations (DP_CONFIGS):
  - "DP-FedAvg (ε=10)" : epsilon 10.0, delta 1e-5, clip_norm 1.0, sigma_multiplier provided in code (sigma is computed and stored).
  - "DP-FedAvg (ε=5)" : epsilon 5.0, delta 1e-5, clip_norm 1.0
  - "DP-FedAvg (ε=1)" : epsilon 1.0, delta 1e-5, clip_norm 1.0
- Noise application: effective server noise per weight tensor uses sigma / n_clients because averaging reduces sensitivity by factor n_clients.
- Privacy accounting: simple per-round composition is used (epsilon per round ≈ epsilon/√T; cumulative epsilon is accumulated). The notebook clearly comments that this is a simplified/analytical bound and recommends tighter accounting (RDP/Moments Accountant) for formal guarantees.
- Client-level vs sample-level DP: The implementation performs client-level clipping and server-side noise addition after aggregation. The notebook states the mechanism as DP-FL with Gaussian noise; the code implements clipping of per-client updates (sensitivity control) and server noise, which is consistent with client-level DP-style protection. However: do not treat this as a formal proof of (ε,δ)-DP without running a proper accountant (RDP/Moments accountant). The code itself produces ε_spent estimates using the simplified composition described above (see privacy analysis section added in the notebook).

Important limitations (stated in code and here):
- The privacy accounting in the code uses simple analytical composition; it is not the tightest available method.
- The repository does not claim any formal, rigorously proven ε,δ pair beyond the computed conservative estimates in the notebook.
- Use RDP/Moments Accountant for production-level claims.

---

## Federated explainability (what the code implements)

- Technique: Surrogate-model SHAP (teacher–student) approach:
  - For a saved FL global-model checkpoint, predictions (soft labels) on a chosen client's feature matrix are obtained.
  - A surrogate XGBoost classifier is trained on the same features using the FL model's predictions as labels.
  - SHAP TreeExplainer is computed on the surrogate, producing SHAP values that are used as a proxy for feature importance of the original FL model.
- Where explanations are generated:
  - Explanations are produced per checkpoint, on an individual client’s data (in the code the Urban client is used as an example).
  - SHAP stability across rounds is computed by measuring mean absolute SHAP values per feature across checkpoints and reporting coefficient of variation (CV) for the top features.
- Aggregation:
  - The code aggregates feature importance across checkpoint rounds to measure temporal stability (plots of importance vs round; heatmaps and CV calculations).
- Interpretation:
  - These surrogate SHAP values represent how stable the FL model's reliance on features is across communication rounds for the chosen client data distribution.
- NOTE: This is a surrogate-based *client-level* explainability analysis. The code does not implement a federated aggregation of explanation artifacts across clients (e.g., secure aggregation of local SHAP signatures), although the checkpoint approach allows repeated per-client analyses.

---

## Fairness evaluation (status)

- No explicit fairness module (demographic parity, equal opportunity, equalized odds, disparate impact) was found among the root scripts inspected.
- If fairness cells exist in the Jupyter notebook they are not present as separate scripts in the repository root; thus, the repository currently lacks a clearly packaged fairness-evaluation implementation.
- Recommendation: add a dedicated module (see Recommended Structure) to compute group-based metrics and to store group definitions (protected attributes) used in evaluation.

---

## Robustness evaluation (what is present)

Implemented robustness/generalisation analyses (code-derived):

- DP privacy–utility trade-off experiments:
  - Trains DP variants (ε = 10, 5, 1) and plots AUC convergence vs non-DP baseline; the code saves the privacy-utility tradeoff plot (saved_plots/s29_5_privacy_analysis.png).
- Cross-dataset generalisation:
  - Zero-shot transfer evaluation from Kaggle-trained models (centralized and federated) to OASIS-1 clinical data. Metrics computed: AUC, F1, Recall, Specificity, Accuracy, Matthews Correlation Coefficient (MCC); results saved to saved_reports/cross_dataset_oasis1.csv and plotted to saved_plots/s29_6_cross_dataset_oasis.png.
- SHAP stability across FL rounds (stability of feature importance as training proceeds) — can be considered robustness of explanations over training.

Not implemented (in root scripts inspected):
- Explicit adversarial robustness, poisoning experiments, or client dropout simulations (unless present inside the main notebook cells not exposed as root scripts).

---

## Dataset

| Property | Description |
|---|---|
| Dataset | Alzheimer's Disease Dataset (Kaggle) |
| Source | Kaggle — https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset |
| Data Type | Structured clinical data (demographic / clinical features) |
| Availability | Public (Kaggle) |

OASIS-1 (for cross-dataset validation) is referenced and code contains download instructions and mapping logic:
- OASIS-1 URL (project): https://www.oasis-brains.org/#data  
- The notebook provides code to download a mirror of oasis_cross-sectional.csv when running in a notebook environment.

The code maps and aligns overlapping features for zero-shot transfer (Age, MMSE, Gender, EducationLevel) and fills missing features with the training-set median.

---

## Experimental setup (values taken from code)

| Setting | Value / Notes |
|---|---|
| Random seed variable | SEED referenced in code (value set in notebook; check notebook for exact integer) |
| N_ROUNDS | 30 (set in run loops in code) |
| LOCAL_EPOCHS | 3 (LOCAL_EPOCHS defined in code) |
| FL algorithms | FedAvg, FedProx (µ=0.01), Scaffold, FedBN (PyTorch) |
| DP configurations | ε ∈ {10, 5, 1}, δ = 1e-5, clip_norm = 1.0 |
| Surrogate SHAP | XGBoostClassifier(n_estimators=80, max_depth=4) |
| Checkpoint rounds | {5, 10, 15, 20, 25, 30} (default in checkpointing code) |
| Scaler | FINAL_SCALER used (trained on Kaggle train set in notebook) |
| Models saved | saved_models/ckpt_{algo}_r{round}.pkl (sklearn) and .pt for PyTorch |

---

## Evaluation metrics (computed by code)

Metrics that are explicitly computed in the scripts/notebook:

- Predictive performance:
  - Accuracy
  - F1-score
  - ROC-AUC (ROC-AUC is used extensively in plots)
  - Recall (sensitivity)
  - PR-AUC (average precision)
  - Specificity (computed in OASIS cross-dataset cell)
  - Matthews Correlation Coefficient (MCC) — computed in OASIS cross-dataset evaluation
- Privacy accounting:
  - Epsilon_spent (cumulative ε estimate under simplified composition in DP-FL runs)
- Explainability:
  - Mean absolute SHAP value per feature; coefficient of variation (CV = std/mean) across rounds for stability analysis

Do not assume other metrics outside the above unless added in the notebook.

---

## Results

The repository contains code that generates and saves results when the notebooks are executed. The repository root includes helper scripts to add/patch functionality in the notebooks (FedBN pytorch support, DP-FL runs, SHAP stability, OASIS cross-dataset). The code saves reports and plots to the following paths when executed:

- saved_plots/s24_shap_stability_real.png (SHAP stability vs rounds)
- saved_plots/s29_5_privacy_analysis.png (privacy-utility tradeoff)
- saved_plots/s29_6_cross_dataset_oasis.png (cross-dataset AUC comparisons)
- saved_reports/cross_dataset_oasis1.csv (cross-dataset numeric results)
- saved_models/ckpt_{algo}_r{round:02d}.pkl or .pt (checkpoints)

Note: The repository currently does not include pre-generated result files at the root (unless present in hidden folders). To produce numeric results and figures, run the main notebook(s) in order; the notebook cells will write the files listed above.

If you would like, I can run a quick pass over the main notebook cells and extract specific output tables/figures if they are already saved in the repository; otherwise, running the Jupyter notebook in your environment will generate these outputs.

---

## Repository structure (CURRENT)

Files and notable entries present at the repository root (as inspected):

- alzheimers_FL_sections_1_20_30 (2).ipynb — primary Jupyter notebook orchestrating dataset preprocessing, FL experiments, DP experiments, SHAP analyses and cross-dataset validation.
- fix_W2_fedbn_pytorch.py — helper script providing a PyTorch FedBN implementation, FedBN aggregation, PyTorch training/evaluation wrappers, and integration into the FL training loop.
- fix_W4_local_train.py — corrected local_train function that initializes sklearn MLP architecture properly and injects global weights before local training.
- fix_W5_dp_fl.py — DP-FL Gaussian mechanism code, DP configuration (ε=10,5,1), noise computation, DP-FedAvg training loop and privacy-analysis plotting.
- fix_W6_shap_stability.py — SHAP stability analysis using saved FL checkpoints and a surrogate XGBoost approach.
- fix_W7_oasis_validation.py — OASIS-1 cross-dataset generalisation (zero-shot transfer) code and reporting.

(There may be additional files or directories inside the notebook when expanded; the above list reflects the top-level files inspected in the repository root.)

---

## Recommended repository structure (suggested for maintainability and reproducibility)

The current repository mainly holds an orchestrating notebook and multiple patch scripts. For better maintainability and reproducibility, consider reorganising into a small, clear package structure while preserving notebooks as reproducible experiments:

Suggested layout:

- README.md
- notebooks/
  - alzheimers_FL_sections_1_20_30.ipynb
- src/
  - src/data/loader.py                # dataset load and mapping utilities
  - src/data/preprocessing.py         # feature selection/scaling
  - src/federated/server.py           # server loop & aggregation (FedAvg, FedProx)
  - src/federated/client.py           # client local_train (sklearn path)
  - src/federated/torch_client.py     # PyTorch FedBN client utilities
  - src/federated/aggregation.py      # fedavg_aggregate, fedbn_aggregate
  - src/privacy/dp_fl.py              # compute_gaussian_sigma, clip_weights, add_gaussian_noise, run_dp_fl_training
  - src/explainability/shap_surrogate.py  # SHAP surrogate training and stability analysis
  - src/evaluation/metrics.py         # evaluation helpers (ROC-AUC, F1, Specificity)
  - src/utils/io.py                   # checkpoint saving/loading helpers
- configs/
  - experiments.yml                   # experiment hyperparameters (n_rounds, local_epochs, DP_CONFIGS)
- results/
  - saved_plots/
  - saved_reports/
- saved_models/
- requirements.txt
- setup.cfg / pyproject.toml
- tests/

Rationale:
- Separates core functionality (reusable modules) from experiment orchestration (notebooks).
- Easier unit testing and re-use by other projects or CI pipelines.
- Central config files for experiment replication.

I recommend implementing this restructure if you intend to maintain and extend these experiments. I did not rename or move files; this is a purely recommended mapping.

---

## Installation

The repository does not include a requirements.txt in the root as inspected. Install the common packages used by the notebook and scripts. The notebook uses sklearn, pandas, numpy, xgboost, shap, joblib, matplotlib, seaborn and (optionally) torch for FedBN.

Example (conda + pip) environment setup (adjust Python version and package versions as needed):

1. Clone the repo
   ```
   git clone https://github.com/MdRifat-Hossen/Trustworthy-Federated-Learning-for-Privacy-Preserving-Alzheimer-s-Disease-Prediction.git
   cd Trustworthy-Federated-Learning-for-Privacy-Preserving-Alzheimer-s-Disease-Prediction
   ```

2. (Optional) Create and activate a virtual environment:
   - Using venv:
     ```
     python -m venv .venv
     source .venv/bin/activate    # macOS / Linux
     .\.venv\Scripts\activate     # Windows PowerShell
     ```
   - Or using conda:
     ```
     conda create -n ad-fl python=3.8
     conda activate ad-fl
     ```

3. Install core dependencies (example):
   ```
   pip install numpy pandas scikit-learn matplotlib seaborn joblib xgboost shap
   ```
   If you plan to run FedBN (PyTorch path):
   ```
   pip install torch torchvision
   ```
   (Install the correct torch build for your CUDA / CPU environment — see https://pytorch.org/.)

4. (Optional) Additional packages used in notebooks:
   ```
   pip install scikit-learn seaborn ipython jupyterlab
   ```

Note: Because versions were not specified in the repository root, I did not add fixed version pins. For reproducibility, create a requirements.txt or environment.yml with pinned versions after validating successful notebook runs.

---

## Usage (how to run experiments)

Primary entry point: the Jupyter notebook file alzheimers_FL_sections_1_20_30 (2).ipynb. The notebook contains sequential sections (numbered) to load data, preprocess, simulate clients, train federated models, run DP-FL variants, run SHAP stability analysis, and perform OASIS-1 cross-dataset validation.

Typical workflow:

1. Prepare dataset
   - Download the Kaggle Alzheimer's dataset and place it where the notebook expects it, or adjust the dataset loader cells in the notebook.
   - Optionally, download OASIS-1 for cross-dataset evaluation; the notebook contains a helper block to fetch a mirror if not present.

2. Start Jupyter / Colab and open the notebook:
   ```
   jupyter lab
   # or
   jupyter notebook
   ```

3. Run cells in order. Key sections added/modified by helper scripts include:
   - Section 19: model architecture and FL implementations (sklearn and PyTorch FedMLP)
   - Section 20: FL training loops (run_fl_training and run_fl_training_torch)
   - Section 24.3: SHAP stability analysis (fix_W6)
   - Section 29.5: DP-FL privacy analysis and plots (fix_W5)
   - Section 29.6: OASIS-1 cross-dataset validation (fix_W7)

4. Outputs and saved files:
   - Checkpoints saved to saved_models/ (ckpt_{algorithm}_rXX)
   - Plots saved to saved_plots/
   - Cross-dataset numeric report saved to saved_reports/cross_dataset_oasis1.csv

If you prefer to run non-interactively, extract the relevant functions from the notebook into a Python script following the recommended structure and call them with appropriate arguments.

---

## Reproducibility

- Dataset availability: The Kaggle Alzheimer's dataset is public (link above). OASIS-1 is available from https://www.oasis-brains.org/#data.
- Random seeds: code references a SEED variable for reproducibility; check the notebook's initial cells to confirm the integer used for experiments.
- Configuration files: DP_CONFIGS, FL_CONFIGS, N_ROUNDS, LOCAL_EPOCHS are defined in notebook code cells and can be exported to a YAML/JSON config for reproducible runs.
- Saved outputs: running the notebooks produces saved_models, saved_plots, and saved_reports folders as the code instructs.
- Note in repository README: "For reproducibility, the code will be made available upon reasonable request to the corresponding author." (This is retained as part of the project information; the code is already present in this repository. Dataset access via Kaggle may require login and acceptance of any dataset terms.)

---

## Authors

| Author | Affiliation | Email | Role |
|---|---:|---|---|
| Md Rifat Hossen | Department of Information and Communication Engineering, Pabna University of Science and Technology | rifat.220614@s.pust.ac.bd | Author |
| Ishtiaq Ahammad | Department of Information and Communication Engineering, Noakhali Science and Technology University | ishtiaq@nstu.edu.bd | Corresponding Author |

---

## Citation (BibTeX template)

Please adapt to the final paper details (journal/conference, year, DOI) when available.

```bibtex
@article{Hossen_Ahammad_TrustworthyFL,
  title = {Trustworthy Privacy-Preserving Federated Learning for Alzheimer's Disease Prediction Using Clinical Data with Differential Privacy, Federated Explainability, Fairness, and Robustness Evaluation},
  author = {Md Rifat Hossen and Ishtiaq Ahammad},
  journal = {PLACEHOLDER_JOURNAL_OR_ARCHIVE},
  year = {YEAR},
  note = {Preprint / Repository available at: https://github.com/MdRifat-Hossen/Trustworthy-Federated-Learning-for-Privacy-Preserving-Alzheimer-s-Disease-Prediction},
}
```

---

## Data availability

The dataset used in this study is publicly available:

Alzheimer's Disease Dataset (Kaggle): https://www.kaggle.com/datasets/rabieelkharoua/alzheimers-disease-dataset

For reproducibility, the code will be made available upon reasonable request to the corresponding author.

---

## Contact

Corresponding author:

Ishtiaq Ahammad  
Department of Information and Communication Engineering  
Noakhali Science and Technology University  
Noakhali-3814, Chattogram, Bangladesh  
Email: ishtiaq@nstu.edu.bd

---

## Research disclaimer

This repository is intended for academic and research use only. The models and analyses here are exploratory and should not be used as clinical diagnostic tools. Predictions produced by these models do not replace professional medical assessment. Privacy, fairness, and robustness findings are limited to the experimental settings implemented in the notebook(s) (data partitions, preprocessing choices, DP accounting method) and should not be taken as universally guaranteed without further rigorous evaluation and tighter privacy accounting.

---

If you would like, I can:
- Extract the exact values for CLIENT_DATA (number and names of clients) and SEED by parsing the notebook cells to include precise counts in the README and configuration tables.
- Generate a requirements.txt by scanning import statements in the notebook and helper scripts and pinning tested versions.
- Produce a small script to convert the current notebook-centric workflow into the recommended src/ package structure for easier reuse and testing.
