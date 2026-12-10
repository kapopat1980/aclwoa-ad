# ACL-WOA: leakage-free evaluation of chaotic Lévy-flight whale optimisation for deep feature selection in Alzheimer's disease staging

Code, raw results and analysis scripts for the manuscript

> Gondalia V, Popat K, Parekh D. *Leakage-free evaluation of chaotic Lévy-flight whale optimisation for deep feature
> selection in multi-stage Alzheimer's disease classification from structural MRI.* (submitted to Brain Informatics)

Every number in the manuscript is computed by the scripts in `analysis/` from the raw result files in
`results_final/raw/`. The summary tables, figures and `numbers.json` produced from them are in `results_final/`.

## Contents

```
aclwoa/         optimiser package
  aclwoa.py       ACL-WOA: C1 chaotic initialisation, C2 chaotic coefficients, C3 adaptive Lévy step,
                  C4 elite opposition-based learning, C5 reference-relative binary transfer
  baselines.py    WOA, GWO, PSO, GA, HHO, SSA, MPA, AOA, SMA, CWOA (2018), IWOA (2022), LSWOA (2025)
  fitness.py      C6 fitness: alpha (1 - BA) + (1 - alpha) |S|/|F|, GPU k-NN, subject-grouped inner CV
  chaos.py        logistic-tent and logistic maps, Mantegna Lévy steps, transfer functions
  registry.py     algorithm registry and ablation variants (including "WOA + C3 only")
experiments/    CEC2017 / CEC2022 runner (E1 and continuous ablation; patched opfunu Schwefel function)
pipeline/       prepare_oasis (slices), prepare_volumes (3D), prepare_kaggle4 (matching to OASIS-1), folds,
                finetune (2D end-to-end and backbone fine-tuning), train3d (3D baseline),
                run_fs (feature selection E2/E4/E5), selectors (mRMR, ReliefF, LASSO, PCA, RFE), xai (E7)
analysis/       metrics, statistics (Wilcoxon-Holm, Friedman-Nemenyi, Nadeau-Bengio), report (tables and figures),
                stats_official.py, stats_woa_c3.py, extra_stats.py, build_supplement.py, crosscheck_cec.py
notebooks/      the Kaggle notebooks used to run every experiment (see "Reproducing" below)
kaggle/         shell versions of the run steps; RUN_ON_KAGGLE.md
tests/          unit and smoke tests with a synthetic OASIS-format generator
docs/           design_decisions_log.md (every decision and deviation, in order), reference lists
results_final/    (zipped so the repository has fewer than 100 files; unzip before use)
  raw_results.zip -> raw/  per-run CSV files of every experiment (CEC runs, selection runs, masks, subject probabilities,
                  end-to-end predictions); cec_official_10000D and cec_woa_c3 hold the later robustness runs
  tables.zip -> tables/, tables_3class/  summary tables, statistical test outputs and numbers.json (four-class analysis and CEC)
  figures.zip -> figures/  all figures (PNG at 300 dpi and PDF)
  subjects.csv    the 198-subject OASIS-1 cohort with labels
```

CEC convergence curves (`*.npy`, about 110 MB) are not included; they are available from the authors.

## Data

* **OASIS-1** cross-sectional MRI (https://sites.wustl.edu/oasisbrains/), used under the OASIS data use terms.
  The notebooks download the discs directly. The data are not redistributed here.
* **Kaggle / Mendeley 4-class Alzheimer MRI images**, Mendeley Data, https://doi.org/10.17632/3r8hw8wmmk.1.
  Not redistributed here.

## Reproducing

All experiments were run on Kaggle (CPU sessions for CEC, 2 x NVIDIA T4 for the MRI experiments).
Upload this repository as a Kaggle dataset and run the notebooks in `notebooks/` in this order:

| Notebook | What it runs |
|---|---|
| phase1_data_preparation | OASIS-1 slices, cohort, folds; Kaggle-set matching |
| phase2_gpu_finetuning | 2D end-to-end networks (E3), leakage experiment (E6), backbone fine-tuning on s1 |
| phase3_feature_selection, phase3b_finish | feature selection (E2), feature sets, representation leakage, post hoc analysis, Grad-CAM (E7) |
| e1_cec_benchmark_shard_v3 | CEC2017 / CEC2022 benchmark, 16 shards (E1) and continuous ablation |
| e1_cwoa_cec_shard, phase4_cwoa_and_3class | CWOA on CEC and OASIS-1; three-class analysis |
| fix1_woa_c3_cec_shard, fix23_ablation_sensitivity_xgb | WOA + C3 on all CEC suites; MRI ablation and sensitivity with XGBoost |
| official_cec_d30_shard, cnn3d_baseline | CEC2017 D = 30 at the official budget (15 shards); 3D end-to-end baseline |

Then regenerate every table and figure from the raw results:

```bash
cd results_final && unzip raw_results.zip && unzip tables.zip && unzip figures.zip && cd ..
pip install -r requirements.txt
python -m analysis.report --results results_final/raw --prep results_final --figures out/figures --tables out/tables
python -m analysis.report --results results_final/raw --prep results_final --figures out/figures3 --tables out/tables3 --dataset oasis3 --n-classes 3
```

Quick check of the optimisers (CPU, about 2 minutes): `python tests/test_optimisers.py`

## Licence

Code: MIT (see LICENSE). Result files: CC BY 4.0.

## Citation

See `CITATION.cff`. Please also cite OASIS-1 (Marcus et al., 2007, https://doi.org/10.1162/jocn.2007.19.9.1498)
when using the data.
