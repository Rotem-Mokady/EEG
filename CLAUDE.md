# CLAUDE.md — EEG-PD-Bench (undergraduate final project)

This file gives Claude (and any new team member) the full context of the project so far,
so that work can continue from the same point in a new conversation.
Read it fully before doing anything in this repo.

> **Branch status (Dec 2026):** the current state of the work is on the branch **`add-three-labs`**
> (data, notebook and `src/` for all five labs). `master` still has the earlier 2-lab version
> (LEMON + Iowa only). Until `add-three-labs` is merged, continue the work from that branch.

---

## 1. The project in one paragraph

Undergraduate final project (Tel Aviv University) on **predicting Parkinson's disease (PD) from
resting-state EEG (rsEEG)** with **classical EEG features and simple ML models**. The end product is
an open-source benchmark package, **EEG-PD-Bench**: given features `X` (subject × segment × feature),
targets `Y` and a set of untrained models `M`, it trains, tunes and evaluates all models under one
fixed protocol. See `README.md` for the full scientific background, goals and the planned API.

**Prediction tasks**
| Task | Type | Target |
|---|---|---|
| HC vs. PD | binary classification | `group` |
| Motor severity | regression | `updrs_part_iii` (MDS-UPDRS Part III) |
| Cognitive performance | regression | `moca` |

**Evaluation protocol (planned)**
- Subject generalization: repeated, stratified, **nested** K-fold CV; splits always **by subject**, stratified so every site is in each fold.
- Dataset generalization: **leave-one-site-out** — each of the five sites is held out in turn (train on the other four), results reported per held-out site.
- Clinical correlations of out-of-fold predictions with age, sex, LEDD.
- At least one linear model (e.g. logistic / regularized linear regression) and one non-linear model (e.g. XGBoost) per task.
- **Unit of training = one 10-second segment; unit of splitting and evaluation = subject.**

## 2. People

- **Students:** Rotem Mokady (repo owner, GitHub `Rotem-Mokady`), Noa Ben Shimon.
- **Lab:** LEMON lab (Laboratory for Early Markers Of Neurodegeneration), Tel Aviv Sourasky Medical Center (Ichilov), headed by Prof. Anat Mirelman.
- **Lab mentors:** Dr. Inbal Maidan, Daniel Vered.
- **Academic advisor:** Prof. Ruth Bar-Shir.

## 3. Data

All under `data/` (and `images/`):

| File | Granularity | Content |
|---|---|---|
| `data/participants.csv` | 1 row per subject | `dataset, participant_id, source_subject_id, group (PD/HC), age, sex, moca, updrs_part_iii` |
| `data/resting_state_eeg_segment_wise_features_301126.csv` | 1 row per subject × 10-s segment × electrode (long format) | `dataset, subject, group, segment_index, onset_s, duration_s, electrode` + 27 feature columns |
| `data/Electrode_to_Brain_Region_Map.xlsx` | 1 row per electrode | hemisphere (Left/Midline/Right) + lobe → brain region (e.g. `Left Frontal`) |
| `images/head_map_regions.png` | image | top-view head template; each of the 13 regions painted in a unique key colour (used by the head maps in EDA §7.8) |

**Sites / labs.** In the files the labs appear as dataset codes. **Always call them by lab name in
written analysis, plots and text.** The mapping is defined once, in `LABS_TO_NAMES` in `src/eeg_data_prep.py`.

| Lab | Dataset code | Subjects with EEG | Recording length |
|---|---|---|---|
| **LEMON** (Ichilov) | `ds007526` | 144 (116 PD, 28 HC) | 230 s |
| **Iowa** | `ds004584` | 149 (100 PD, 49 HC) | 110–330 s |
| **UNM** (New Mexico) | `ds003490` | 50 (25 PD, 25 HC) | 60 s (6 segments) |
| **UCSD** (San Diego) | `ds002778` | 29 (13 PD, 16 HC) | 170–180 s |
| **Turku** (Finland, OSF) | `pehj9` (`turku_osf-pehj9` in `participants.csv`, mapped via `DATASET_ALIASES`) | 27 (7 PD, 20 HC) | 100–150 s |

15 subjects in the clinical table have no EEG (13 PD from Turku, 2 PD from UCSD) and drop out in the merge.

**Clinical variables by site:** sex and age everywhere; MoCA only at LEMON and Iowa; UPDRS-III for PD at
LEMON, Iowa, UNM, Turku and for HC at LEMON and Turku, not at UCSD. Disease duration and LEDD are planned to be added.

**27 EEG feature types** (per segment × electrode), grouped into families:
- Signal complexity: `HFD`, `LZC`, `PermEn`
- Relative band power: `{delta,theta,alpha,beta,gamma}_relative_bandpower` (sum exactly to 1 → full multicollinearity)
- Absolute power: `total_bandpower` (very heavy-tailed → analysed in log10)
- FOOOF aperiodic: `fooof_offset`, `fooof_exponent`
- FOOOF periodic peaks: `fooof_{band}_{cf,pw,bw}` (NaN = "no peak found"; missingness is informative)
- Quality control: `qc_segment_ptp_max_uv` (identical on all electrodes → effectively one segment-level column)

19 electrodes (10-20 system, same montage in all five labs) → 13 brain regions (7 of them contain a single electrode).

## 4. Repository layout and conventions

```
EEG-EDA.ipynb          # the EDA notebook (markdown in Hebrew, code/plots in English)
src/eeg_data_prep.py   # reusable data preparation: lab mapping + EEGDataPreparer class
data/                  # feature file, clinical table, electrode-to-region map
images/                # head-map template and figures
requirements.txt       # Python >= 3.10
README.md, LICENSE     # BSD-3-Clause
```

- **Reusable code goes in `src/`, not copy-pasted between notebooks.** Data preparation lives in the
  class `EEGDataPreparer` (one method per EDA sub-section 3.2–3.5), so the modelling stage can do:
  ```python
  import pandas as pd
  from src.eeg_data_prep import EEGDataPreparer
  participants_df = pd.read_csv('data/participants.csv')
  eeg_df = pd.read_csv('data/resting_state_eeg_segment_wise_features_301126.csv')
  full_df = EEGDataPreparer(participants_df, eeg_df).run()
  ```
- `src/eeg_data_prep.py` also holds `LABS_TO_NAMES`, `DATASET_ALIASES`, `normalize_dataset_code` and `site_from_id`.
  **A new lab = add it to `LABS_TO_NAMES` (and `DATASET_ALIASES` if spelled differently in a file) and to `SITE_COLORS` in the notebook** (an assert checks every lab has a colour).
- `full_df`: one row per (subject, segment), index = `external_participant_id`, a string `'<lab name>_<subject>'`
  (e.g. `('ds007526', 'sub-001')` → `'LEMON_001'`, `('turku_osf-pehj9', 'sub-01')` → `'Turku_01'`);
  columns = 5 clinical + `onset_s` + 513 EEG columns named `<electrode>_<feature>` (e.g. `Fp1_HFD`).
- Run notebooks from the repo root; paths are set by `DATA_DIR` / `IMAGES_DIR` in the loading cell.
- **Notebook style** (keep it consistent when adding sections):
  - Markdown cells in Hebrew, wrapped in `<div dir="rtl"> … </div>`; code blocks / file trees inside `<div dir="ltr">`.
  - Plot text, printed output and code comments in **English** (matplotlib does not render Hebrew properly).
  - Fixed colours throughout: `GROUP_COLORS` (HC blue `#2a78d6`, PD orange `#eb6834`), `SITE_COLORS` (one per lab), `SEX_LINESTYLES` (F solid, M dashed), `DIVERGING_CMAP`.
  - Each analysis: short explanation before the code → plot/table → a "what we see" interpretation cell after it.
  - Statistics conventions: Mann-Whitney U with rank-biserial *r* as effect size for two groups, Kruskal-Wallis η² for the five sites, χ² for sex, Spearman for correlations, Benjamini–Hochberg FDR for multiple comparisons (`* = FDR p < 0.05`).
  - Clinical statistics are done on the subject-level table (`subjects_df`), never on segment rows.
- Useful helpers already defined in the notebook: `eeg_col`, `feature_of`, `FEATURE_FAMILIES`, `PHYSIO_FEATURES`, `LOG_FEATURES`,
  `REGION_ORDER`, `ELECTRODES_BY_REGION`, `subjects_df`, `segment_meta`, `subject_means` (time-mean per electrode),
  `subject_region` (time-mean per region), `bh_fdr`, `rank_biserial`, `effect_grid`, `annotated_heatmap`,
  `variance_decomposition`, `kruskal_eta2`, `site_eta_grid`, `residualize_on_age`, `plot_head_map`,
  `plot_feature_over_time`, `nan_slopes`,
  `subject_whole` (whole-head mean per subject), `SITE_ORDER`, `consistency` (within-lab PD vs HC table from 7.7.5),
  `site_correlation_table` (Spearman ρ per lab + within-site average + pooled), `fisher_z_average`, `partial_spearman`
  (rank-based partial correlation adjusting for age and optionally lab dummies), `MIN_SUBJECTS_PER_CORR` (10).

## 5. Where we are — status

- [x] Background research and background presentation (Canva).
- [x] Data-preparation module (`src/eeg_data_prep.py`), generalized to five labs.
- [x] EDA notebook, sections 1–9, on all five labs (399 subjects) — branch `add-three-labs`.
- [x] EDA §7.9: EEG features vs UPDRS-III and MoCA within PD (commits `a99034a`, `5d2138f`).
- [ ] Review and merge `add-three-labs` into `master` (no PR opened yet).
- [ ] Remaining EDA follow-ups (see §6) — **this is the current working point**.
- [ ] Modelling pipeline (subject generalization, leave-one-site-out, clinical correlations).

### EDA notebook map (`EEG-EDA.ipynb`)
1. Setup · 2. Loading · 3. Data preparation (3.1–3.5, via `EEGDataPreparer`) · 4. Column groups, feature families, brain regions, subject-level table ·
5. Clinical features (missingness, composition, distributions, PD vs HC tests, inter-correlations) · 6. Time column (`onset_s`) ·
7. EEG features: 7.1 missing values, 7.2 QC column, 7.3 distributions, 7.4 variance decomposition (subject / electrode / time),
7.5 PD vs HC per region and electrode, 7.6 redundancy,
7.7 site effect (7.7.1 lab profiles, 7.7.2 site vs diagnosis strength, 7.7.3 which lab differs, 7.7.4 is it age?, 7.7.5 does PD vs HC replicate in every lab?, 7.7.6 PCA),
7.8 region summary + head maps,
7.9 EEG vs UPDRS-III and MoCA within PD (7.9.1 sample and target per lab, 7.9.2 pre-specified hypotheses, 7.9.3 all features: consistency across labs,
7.9.4 partial correlation for age and lab, 7.9.5 per brain region, 7.9.6 diagnosis axis vs severity axis) ·
8. Features over time by sex × group × age decade (8.1 subgroup sizes, 8.2 trajectories, 8.3 within-subject slopes) ·
9. Summary of findings.

### Key findings so far (from §9 — five labs, 399 subjects)
- 399 subjects: 261 PD, 138 HC (~1.9 : 1); 6,656 segment rows; recordings contiguous from 0 s. LEMON and Iowa data unchanged from the 2-lab version.
- Age balanced overall (median 68 in both groups) but **not within site** (LEMON HC younger than PD, Iowa HC older; balanced in the three new labs). Sex imbalanced (63% male PD vs 51% HC, χ² p ≈ 0.02). MoCA lower in PD (LEMON + Iowa only).
- **`updrs_part_iii` nearly encodes the label and is missing in a site-dependent way → never use it as an input feature** (only as a regression target).
- Artifact rate differs by lab: segments with QC > 200 µV — Turku 10.8%, Iowa and UCSD ~7%, LEMON and UNM 3–3.5%.
- Most variance of the main features is between subjects (~45–73%); FOOOF peak parameters vary mostly segment-to-segment (57–84%).
  → Subject summary = **time-mean per electrode**, optionally averaged per region.
- **Theta increase in PD is the most robust marker:** significant in all 13 regions (r ≈ 0.38–0.54, strongest at Fz) **and replicates in all five labs** (r 0.26–0.66). A theta peak is found much more often in PD, in every lab.
- Lower beta and complexity (HFD, LZC) and lower alpha peak frequency in PD, now significant in all regions; higher total power / FOOOF offset. No consistent left/right asymmetry.
- High redundancy: alpha relative power vs alpha peak power ρ ≈ 0.94; HFD vs gamma relative power ρ ≈ 0.92; HFD vs PermEn ρ ≈ 0.89; between-electrode ρ ≈ 0.67–0.87 for power/complexity features, 0.29–0.49 for FOOOF peaks.
- **Site effect > diagnosis effect in every region** (median η² ≈ 0.05 for lab vs 0.02 for diagnosis; complexity, gamma, alpha η² 0.10–0.18).
  **LEMON is the outlier lab** (lower complexity and gamma, higher alpha); PCA axis 1 (25% of variance) mainly separates LEMON.
  ~37% of the site effect in HC is explained by age; in PD, adjusting for age barely changes it.
  **The pooled complexity/alpha PD-vs-HC effects are partly inflated by site composition** (e.g. HFD pooled r ≈ −0.36 vs −0.23 within labs, ≈ −0.06 within LEMON).
- **Severity and cognition within PD (§7.9, descriptive only, not for feature selection):**
  - **Site effect in the target itself:** PD UPDRS-III median is 11 at Iowa vs 20–23 at the other labs (η² = 0.25); MoCA does not differ between LEMON and Iowa.
    Within-lab correlations exist for UPDRS-III at LEMON, Iowa, UNM and for MoCA at LEMON, Iowa only (Turku's 7 PD enter pooled only).
  - **UPDRS-III links are weak and lab-dependent:** best within-site |ρ| ≈ 0.23 (alpha relative power, negative); after adjusting for age + lab only 5/26 features are significant (|ρ| ≈ 0.17–0.21: more theta, less alpha, gamma/theta peak bandwidth).
    All within-lab significance comes from LEMON. Pooled ρ misleads both ways: inflates HFD (−0.16 pooled vs 0.01 within) and hides alpha (−0.015 pooled vs −0.23 within).
  - **MoCA links are moderate and consistent:** 13 features significant pooled, 12 after age + lab; strongest is more alpha with better cognition (ρ ≈ 0.35 within labs, 0.29 adjusted, significant in all 13 regions). The theta link (−0.22) is partly age.
  - No distinct "severity region". Diagnosis axis vs severity axis overlap partly for UPDRS-III (ρ = 0.52 across features), barely for MoCA (ρ = −0.18).
  - Caveat: `fooof_gamma_bw` is among the strongest correlates but partly sits on the FOOOF bound (12).
  → Regression will be much harder than classification: compare with baselines (train median; age-only for MoCA) and use leave-one-site-out for regression too.
- Features are approximately stationary over the recording (negligible drift, no PD vs HC difference in drift) → segments can be treated as repeated measurements of the same subject.

## 6. Continuing the EDA — open items

When a teammate asks to "continue the EDA", start here: check out `add-three-labs` (or `master`, once merged),
read §9 of the notebook, then ask which item to take on (or suggest the next one). Open items, roughly in priority order:

1. **Artifact handling**: decide a QC threshold on `qc_segment_ptp_max_uv` (segments / subjects with median > 200 µV look like artifacts; rates differ by lab) and check how removing them changes the findings.
2. **Site handling plan**: within-site normalization vs. harmonization (e.g. ComBat); check how the PD vs HC results look without LEMON.
3. **FOOOF peaks**: imputation vs. a "peak found" indicator; how to treat values sitting on the fitting bounds (bandwidth exactly 1 / 12, centre frequencies at band edges) — ask the lab which bounds were used (more urgent now: `fooof_gamma_bw` is among the strongest correlates of UPDRS-III and MoCA in §7.9).
4. **Redundant features**: which to drop (one of the 5 relative band powers, highly correlated pairs, the 19 duplicated QC columns).
5. **Spatial granularity for modelling**: per electrode (513 cols) vs. 13 regions (351) vs. lobe.
6. **Age and sex** as confounders (stratification / covariates).
7. **Small labs**: Turku (7 PD) and UCSD (13 PD) — how to report leave-one-site-out results on them.
8. Optional: merge extreme age decades in `age_bin_label` (e.g. `<50`, `80+`) if subgroups are too small (§8.1).
9. **Questions for the labs / data providers:** why Iowa's UPDRS-III is about half of the others (MDS-UPDRS vs old UPDRS, ON vs OFF medication);
   whether the 13 Turku PD and 2 UCSD PD without EEG are missing on purpose; whether LEMON's outlier profile is technical (equipment, sampling rate, preprocessing).
10. **Regression setup** (from §7.9): baselines (train-set median; age-only for MoCA), per-lab reporting, MoCA leave-one-site-out = train on one lab, test on the other.
11. When disease duration and LEDD are added to the clinical table: describe them in §5 and update §9.

## 7. Presentations (Canva)

All project presentations are Canva designs. Edit the existing design (via the Canva connector) rather than creating a new one, unless asked.
- Background presentation ("הצגת פרויקט - ניתוח EEG"): https://www.canva.com/design/DAHZ5JVwXr8/RQchyiqOsP1HhyIsl_HK_Q/edit
- Data-analysis stage presentation ("הצגת שלב ניתוח הנתונים"): https://www.canva.com/design/DAHcqtjV78s/-MpiHhI4yA_szdzz3Ogfig/edit

Keep the same fonts, colours and layout across presentations; add speaker notes where relevant; read the
current state before editing (a teammate may be working on it) and don't delete or rewrite slides that weren't mentioned.

## 8. Git workflow (several people work on this repo)

- **Before any change: pull the latest version** of the relevant branch.
- **Never force-push** and never rewrite the history of shared branches.
- If there is a conflict with a teammate's changes: **stop and show it**, don't resolve it alone.
- Each request should say whether to push directly to `master` or to work on a branch and open a PR. **If it wasn't said, ask before pushing.**
- Before committing: run the changed code (for the notebook — run the affected cells / the whole notebook) and make sure it works.
- Commit messages: short, clear, in English, describing what changed.
- After pushing: summarize briefly what changed, on which branch, with a link to the commit or PR.
- The notebook is committed with its outputs, so the findings are readable on GitHub.
