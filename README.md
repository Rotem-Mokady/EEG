# EEG-PD-Bench

[![License](https://img.shields.io/badge/License-BSD_3--Clause-blue.svg)](LICENSE)

**A benchmark for clinical prediction tasks from resting-state EEG (rsEEG) in Parkinson's disease.**

> 🚧 **Status: work in progress.** This is an undergraduate final project, currently in the data-exploration phase. The scope below follows the initial project description and will be expanded as the work progresses.

---

## Table of Contents

- [Overview](#overview)
- [Background](#background)
- [Motivation: Why a Benchmark?](#motivation-why-a-benchmark)
- [Goals](#goals)
- [Evaluation Framework](#evaluation-framework)
- [Prediction Tasks](#prediction-tasks)
- [Data](#data)
- [Design Requirements](#design-requirements)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Usage (planned API)](#usage-planned-api)
- [Roadmap](#roadmap)
- [Team & Acknowledgements](#team--acknowledgements)
- [License](#license)

---

## Overview

EEG-PD-Bench is an open-source Python package for training and evaluating machine-learning models on clinical prediction tasks in Parkinson's disease (PD), using features extracted from resting-state EEG.

The package takes three inputs:

| Input | Description |
|-------|-------------|
| **X** | EEG features from one or more datasets, structured as `subject × segment × feature` |
| **Y** | Target values to predict (diagnosis, clinical scores) |
| **M** | A set of **untrained** prediction models (classification or regression) |

It then trains, tunes and evaluates all models under a shared, reproducible protocol, so that results are directly comparable across models, tasks and datasets.

The package will be released publicly as part of this project, for future use by the lab and by the wider research community.

## Background

### Parkinson's disease

Parkinson's disease is a progressive neurodegenerative disorder. Dopamine-producing neurons in the **substantia nigra** gradually die, and the **basal ganglia**, which depend on that dopamine to start movements and hold back unwanted ones, stop working properly. Surviving neurons accumulate misfolded alpha-synuclein protein in clumps called *Lewy bodies*. Symptoms usually appear only after a large share of the dopamine neurons has already been lost. Growing evidence shows that the disease also involves the **cortex**, which is the layer EEG can measure.

| Motor symptoms | Non-motor symptoms |
|----------------|--------------------|
| Tremor, rigidity, slowness of movement (bradykinesia), falls | Memory and attention problems, sleep disorders, depression |

**Diagnosis is clinical.** No single blood test or scan confirms PD. A neurologist takes a history, performs a neurological examination and rules out other causes. This process depends on an expert and can be long and costly. Disease severity is measured with two standard scales:

- **MDS-UPDRS Part III**: a motor examination scored by a neurologist.
- **MoCA (Montreal Cognitive Assessment)**: a short test of cognitive impairment.

### Why EEG?

Electroencephalography (EEG) records the brain's electrical activity through electrodes placed on the scalp. Each electrode picks up the combined activity of millions of neurons, mainly in the cortex, sampled at about 250 times per second.

- **Available:** EEG is already standard equipment in neurology departments.
- **Non-invasive, cheap, fast and portable**, especially compared with imaging such as fMRI.
- **Objective:** it gives a quantitative measure that does not depend on a clinician's rating.
- **High temporal resolution:** it captures changes in brain activity at the millisecond scale.
- **Research evidence:** earlier studies have found differences in EEG features between PD patients and healthy controls, between milder and more severe disease, and between patients with and without cognitive impairment.

### What is already known

About three decades of research point to a few consistent findings:

- **Slowing of brain activity** is the most consistent one: more slow-wave power and a lower dominant frequency, especially in patients with cognitive impairment.
- The **ratio of fast to slow waves decreases** as the disease progresses.
- EEG slowing **predicts future cognitive decline**.

Several problems still stand in the way of clinical use:

- The link between EEG findings and **motor symptoms is inconsistent**.
- **Samples are small**, and every study uses its own processing and feature pipeline.
- Most studies come from a **single center**. Before clinical use, results need standardization and validation across several sites.

## Motivation: Why a Benchmark?

| Challenge | How EEG-PD-Bench addresses it |
|-----------|-------------------------------|
| **Single-center studies:** a model trained at one hospital often loses performance at another | Use data from **five sites** and test models on a site they have never seen (leave-one-site-out) |
| **No baseline:** it is unclear how much improvement new methods actually bring | Build an **open benchmark** with simple models, publishing the code, data splits and predictions so future work can be measured against them |
| **Inconsistent methods:** each study processes data and computes features differently | Process all data the **same way**, with **classical features chosen from the literature** rather than from our own data, to avoid overfitting |

**The long-term vision:** to lay the groundwork for an EEG-based tool with real clinical value, one that helps diagnose PD objectively, simply and cheaply, and helps match treatment to each patient.

## Goals

1. **Build a benchmark** for clinical prediction tasks from rsEEG in PD.
2. **Provide a generic software package** that evaluates any classification or regression model under a fixed, rigorous protocol.
3. **Run a first study** of how well simple, classical ML models perform on classical EEG features across three PD prediction tasks.

## Evaluation Framework

The package evaluates models from three complementary angles:

### 1. Subject Generalization
How well does a model generalize to **new subjects** from the same data distribution?

- **Repeated, Stratified, Nested K-Fold Cross-Validation.**
- The *inner* loop performs hyperparameter tuning; the *outer* loop estimates performance on held-out subjects.
- Splits are always made at the **subject level**, so segments from the same subject never appear in both training and test sets.
- Data from all sites is pooled, and folds are stratified so that **every site is represented in each fold**.

### 2. Dataset Generalization
How well does a model generalize to **a dataset recorded at a different site**?

- **Leave-One-Dataset-Out (LODO)** evaluation.
- Each of the five sites is held out in turn: models are trained on the other four sites and tested on the held-out one (e.g. `{LEMON, Iowa, UNM, UCSD} → Turku`).
- Transfer between datasets is **not symmetric**, so results are reported separately for every held-out site.

### 3. Clinical Correlations
Are the model's predictions related to other subject characteristics?

- Tests the relationship between **out-of-fold predictions** and:
  - demographic variables: **age**, **sex**
  - clinical variables: **LEDD** (levodopa equivalent daily dose)

### Metrics
Performance is reported with a predefined set of metrics suited to each task type (classification vs. regression).

## Prediction Tasks

The initial study covers three tasks:

| Task | Type | Target |
|------|------|--------|
| **HC vs. PD** | Binary classification | Healthy control vs. Parkinson's disease |
| **Motor Severity Prediction** | Regression | MDS-UPDRS Part III (motor examination) score |
| **Cognitive Performance Prediction** | Regression | MoCA (Montreal Cognitive Assessment) score |

At minimum, each task is evaluated with:

- one **linear** model (e.g. Logistic Regression / a regularized linear regressor), and
- one **non-linear** model (e.g. XGBoost).

## Data

### Why features and not raw signals?

A 2-minute recording with 19 electrodes sampled at 250 Hz already contains about **570,000 values per subject**, while the datasets contain only a few hundred subjects. With far more values than subjects, a model memorizes the data instead of learning real patterns (the *curse of dimensionality*). Instead, each channel is summarized by a small set of meaningful features: about **10 features × 19 channels ≈ 190 values per subject**.

### Dataset description

- rsEEG features from recordings of **399 subjects** (261 PD, 138 HC) from **five sites**, each recorded with the same **19 channels**.
- Every recording is split into short **10-second segments**. Recording length differs by site, from **6 segments** (UNM) to **up to 33 segments** (Iowa).
- A fixed set of features is computed **for every segment and every electrode**.
- Models should also use the **spatial** properties of the features (i.e. differences between electrodes).

### Unit of analysis

> ⚠️ **The sample unit for the models is a single EEG segment, not a subject.**
>
> Models are **trained at the segment level**, while **data splitting and evaluation are done at the subject level**. This prevents data leakage between segments of the same subject and keeps the reported performance honest.

### Data sources

Subject counts are for subjects that have both clinical data and EEG features.

| Site | Lab / Source | Dataset ID | Subjects with EEG | Segments per subject |
|------|--------------|------------|-------------------|----------------------|
| **LEMON** | LEMON lab, Tel Aviv Sourasky Medical Center (Ichilov) | OpenNeuro `ds007526` | 144 (116 PD, 28 HC) | 23 |
| **Iowa** | University of Iowa | OpenNeuro `ds004584` | 149 (100 PD, 49 HC) | 11–33 |
| **UNM** | University of New Mexico | OpenNeuro `ds003490` | 50 (25 PD, 25 HC) | 6 |
| **UCSD** | University of California, San Diego | OpenNeuro `ds002778` | 29 (13 PD, 16 HC) | 17–18 |
| **Turku** | Turku, Finland | OSF `pehj9` | 27 (7 PD, 20 HC) | 10–15 |

> **Notes**
> - The dataset IDs are the codes used in the data files. In the analysis each site is referred to by its name; the mapping is defined in `LABS_TO_NAMES` in `src/eeg_data_prep.py`. Turku appears as `turku_osf-pehj9` in the clinical table and as `pehj9` in the EEG features file.
> - 15 subjects in the clinical table have no EEG features (13 PD from Turku, 2 PD from UCSD) and are excluded when the tables are merged.
> - The extracted features and the clinical table are included in `data/`. The raw recordings are available from OpenNeuro and OSF under their own terms.

### Site effect

The data exploration found a **strong site effect**: for many features, the differences between sites are larger than the differences between PD and HC. LEMON differs most from the other sites, and part of the pooled PD-vs-HC difference in some features (e.g. signal complexity) comes from the different PD/HC ratios of the sites. This is why every evaluation keeps sites balanced across folds and also tests generalization to unseen sites (see [Evaluation Framework](#evaluation-framework)).

### Clinical variables

The clinical table currently includes **sex**, **age**, **MDS-UPDRS-III** and **MoCA**, but their availability differs by site:

| Variable | Available for |
|----------|---------------|
| Sex, age | All sites |
| MoCA | LEMON and Iowa only |
| MDS-UPDRS-III | PD patients at LEMON, Iowa, UNM and Turku; healthy controls at LEMON and Turku; not available at UCSD |

**Disease duration** and **LEDD** (used in the clinical-correlation analysis) are planned to be added.

### Features

The features are classical EEG measures, chosen from the literature. They are computed for every segment and every electrode. Examples include:

- **Band power** in each frequency band (delta, theta, alpha, beta)
- **Dominant frequency** (peak frequency)
- **Complexity measures**, which capture how irregular or "chaotic" the signal is

The final feature list will be documented here once it is finalized.

## Design Requirements

The package is designed around the following principles:

- **Simple code-level API** – an easy-to-use programmatic interface (no GUI) for running the full evaluation pipeline.
- **Model-agnostic** – works with any classification or regression model that follows a standard `fit` / `predict` interface.
- **Built-in hyperparameter tuning** – tuning happens inside training and evaluation, which is why nested CV is used rather than plain CV.
- **Identical splits for all models** – every model is evaluated on exactly the same data partitions, so comparisons are fair.
- **Extensible evaluation strategies** – new evaluation approaches can be added later (for example, testing HC-vs-PD classifiers on a healthy-controls-only dataset).
- **Configurable clinical covariates** – additional clinical variables can be added to analyze their relationship with model predictions (initially: age, sex and LEDD).

## Repository Structure

```text
EEG-PD-Bench/
├── data/            # EEG feature file, clinical table, electrode-to-brain-region map
├── images/          # Figures and image templates (e.g. the head map used in the EDA)
├── src/             # Shared Python code (data preparation, evaluation, models)
├── EEG-EDA.ipynb    # Exploratory data analysis
├── requirements.txt
└── README.md
```

## Getting Started

```bash
# Clone the repository
git clone https://github.com/Rotem-Mokady/EEG-PD-Bench.git
cd EEG-PD-Bench

# Create and activate an environment
conda create -n eeg-pd-bench python=3.11
conda activate eeg-pd-bench

# Install dependencies
pip install -r requirements.txt
```

The data files are already in `data/`. Run the notebooks from the repository root, so that the relative paths (`data/`, `images/`, `src/`) resolve.

To build the unified dataset (one row per subject × segment) in your own code:

```python
import pandas as pd
from src.eeg_data_prep import EEGDataPreparer

participants_df = pd.read_csv('data/participants.csv')
eeg_df = pd.read_csv('data/resting_state_eeg_segment_wise_features_301126.csv')
full_df = EEGDataPreparer(participants_df, eeg_df).run()
```

## Usage (planned API)

> The API below is a **design sketch** and may change as the implementation develops.

```python
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.data import EEGDataset
from src.benchmark import Benchmark

# Load features (subject × segment × feature) and targets from all sites
data = EEGDataset.from_files(
    datasets=["LEMON", "Iowa", "UNM", "UCSD", "Turku"],
    target="diagnosis",                 # or "UPDRS_III", "MoCA"
    covariates=["age", "sex", "LEDD"],
)

# Untrained models + hyperparameter search spaces
models = {
    "logreg": (LogisticRegression(max_iter=1000), {"C": [0.01, 0.1, 1, 10]}),
    "xgboost": (XGBClassifier(), {"max_depth": [3, 5], "n_estimators": [100, 300]}),
}

bench = Benchmark(task="classification", models=models, random_state=42)

# Subject generalization: repeated stratified nested K-fold CV
subject_results = bench.evaluate_subject_generalization(data, n_splits=5, n_repeats=10)

# Dataset generalization: leave-one-dataset-out (each direction reported separately)
dataset_results = bench.evaluate_dataset_generalization(data)

# Clinical correlations of out-of-fold predictions
clinical_results = bench.clinical_correlations(subject_results)
```

## Roadmap

- [x] Background research and presentation
- [ ] Data exploration (all five sites; first full EDA done)
- [ ] Data-preparation module (`subject × segment × feature` structure; first version in `src/eeg_data_prep.py`)
- [ ] Subject-generalization pipeline (repeated stratified nested K-fold)
- [ ] Dataset-generalization pipeline (leave-one-dataset-out)
- [ ] Clinical-correlation analysis (age, sex, LEDD)
- [ ] Baseline results: linear vs. non-linear models on all three tasks
- [ ] Documentation and public release of the package

## Team & Acknowledgements

**Students:** Noa Ben Shimon, Rotem Mokady

**Lab supervisors:** Prof. Inbal Maidan, Daniel Vered (LEMON lab)

**Academic advisor:** Prof. Ruth Bar-Shir

This project is an undergraduate final project at Tel Aviv University, carried out in collaboration with the **LEMON lab** (*Laboratory for Early Markers Of Neurodegeneration*), headed by **Prof. Anat Mirelman**. The lab is part of the Center for the Study of Movement, Cognition and Mobility (CMCM) at the Neurological Institute, Tel Aviv Sourasky Medical Center (Ichilov). It works to identify early markers of aging and neurodegenerative disease and to find measures that can predict their course.

We thank the researchers of the University of Iowa, the University of New Mexico, the University of California San Diego and the Turku research group for making their EEG data openly available on OpenNeuro and OSF.

## License

This project is licensed under the **BSD 3-Clause License**. See the [LICENSE](LICENSE) file for details.
