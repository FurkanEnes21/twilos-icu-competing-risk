# Competing ICU death in landmark prediction of prolonged ICU stay

Code and aggregate results for the article *"Accounting for competing ICU death in landmark prediction of prolonged ICU stay: bidirectional MIMIC-III/MIMIC-IV validation and comparison with local large language models"* (Beşkardeş, Pişkin, Aydın, İpçioğlu, Oksal; submitted to the Journal of Biomedical Informatics).

## Data

This repository contains **no MIMIC data and no patient-level derived data**. MIMIC-III v1.4 and MIMIC-IV v2.2 are available to credentialed users from PhysioNet (https://physionet.org) under the PhysioNet Credentialed Health Data Use Agreement. Place the downloaded databases next to the code as `mimic-iii-clinical-database-1.4/mimic-iii-clinical-database-1.4/` and `mimic-iv-2.2/`.

`results/` holds only aggregate results (metrics, confidence intervals, counts). Cells with fewer than 11 patients are suppressed as `<11`.

## Structure

- `code/pipeline/` — study pipeline, run in order:
  - `01_build_cohort_cr.py` competing-risk cohort and partitions
  - `02_extract_new_events.py`, `03_build_features_cr.py` event extraction and 24 h-window features (6/12/24/48 h landmarks)
  - `04_train_designs.py` designs D1–D4 (LR, XGBoost, random forest)
  - `05_evaluate.py` main evaluation (bootstrap CIs, paired comparisons)
  - `06_run_grud.py` GRU-D models
  - `08_llm_compare.py` comparison of local LLM predictions with trained models
  - `09_extra_eval.py <landmark_h>` overlap-free external validation, stratifiers, recalibration, subgroups, decision curves, calibration deciles
  - `10_extraction_check.py` extraction reproducibility check
  - `11_llm_sample_check.py`, `15_llm_sample_audit.py` LLM sample documentation and reconstruction of case/example selection
  - `12_reviewer_analyses.py`, `14_round4_analyses.py` additional sensitivity analyses (survivor-only calibration, D1′ variant, occupancy, intercept update, kNN baselines, simulation, Table 1, missingness, recalibration tests, seed variability)
  - `13_collect_versions.py` software versions
  - `sel.py` feature selector
- `code/grud/` variable definitions (item IDs, units, plausibility limits) and GRU-D model code
- `code/llm/` local LLM benchmark (Ollama) and its evaluation
- `docs/R6_derivation.md` derivation of the survivor-selection bias
- `results/` aggregate outputs used for all numbers, tables and figures in the article

## Running

Python 3.11; see `requirements.txt` (XGBoost and PyTorch with CUDA were used on an RTX 4050 Laptop GPU). Run each script from the folder that contains the MIMIC directories, e.g.

```
python code/pipeline/01_build_cohort_cr.py
```

Note: the scripts were developed with a `jbi/` working folder; adjust the path constants at the top of each script (`ROOT`, `J`) if you use this repository layout.

The local LLMs (qwen2.5:7b, gemma3:4b, llama3:latest) were run with Ollama on the same computer; no patient data were sent to external services. The program that originally built the LLM case file was not retained; `15_llm_sample_audit.py` reconstructs its properties empirically (see the article's supplement).

## License

MIT — see `LICENSE`. Use of MIMIC data remains subject to the PhysioNet DUA.
