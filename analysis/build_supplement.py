"""Supplementary tables workbook (S1-S9), including Nadeau-Bengio corrected 95% CIs (test/train ratio 0.25)."""
import sys, glob, json
from pathlib import Path
import pandas as pd, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis import stats as S
from analysis.report import dl_fold_metrics, DL_NAMES

R, T, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
e2 = pd.concat(pd.read_csv(f) for f in glob.glob(str(R / "fs/oasis/e2/runs_shard*.csv")))
e2 = e2[e2.classifier == "XGB"].groupby(["method", "repeat", "fold"], as_index=False).subj_bacc.mean()
dl = pd.concat(dl_fold_metrics(R / f"dl/oasis/{bb}_e2e_subject", 4).assign(method=f"{nm} (end-to-end)")
               for bb, nm in DL_NAMES.items() if (R / f"dl/oasis/{bb}_e2e_subject").exists())
allf = pd.concat([e2, dl[["method", "repeat", "fold", "subj_bacc"]]])
rows = []
for m, g in allf.groupby("method"):
    v = g.subj_bacc.values
    lo, hi = S.ci95(v); clo, chi = S.corrected_ci95(v, 0.25)
    rows.append(dict(method=m, n_folds=len(v), BA_mean=v.mean(), naive_CI_lo=lo, naive_CI_hi=hi, NB_corrected_CI_lo=clo, NB_corrected_CI_hi=chi))
cci = pd.DataFrame(rows).sort_values("BA_mean", ascending=False).round(4)
sheets = {
    "S1_feature_sets": pd.read_csv(T / "E2b_oasis_feature_sets.csv"),
    "S2_sensitivity": pd.read_csv(T / "E5_oasis_sensitivity.csv"),
    "S3_all_classifiers": pd.read_csv(T / "E2_oasis_all_classifiers.csv"),
    "S4_corrected_CI": cci,
    "S5_CEC_mean_sd": pd.read_csv(T / "E1_cec_mean_sd.csv"),
    "S6_CEC_function_tests": pd.read_csv(T / "E1_cec_wtl_detail.csv"),
    "S7_CEC_rank_by_group": pd.read_csv(T / "E1_aclwoa_rank_by_group.csv"),
    "S8_per_class_ACLWOA": pd.read_csv(T / "E2_aclwoa_per_class.csv"),
    "S9_E2_wilcoxon_full": pd.read_csv(T / "E2_oasis_wilcoxon_holm.csv"),
    "S10_CEC_runtime": pd.concat(pd.read_csv(T / f"E1_time_{k}.csv").assign(suite=k) for k in ("cec2017_D30", "cec2017_D50", "cec2022_D20")),
    "S11_CEC_crosscheck": pd.read_csv(T / "E1_crosscheck_curves_vs_runs.csv"),
    "S12_tissue_enrichment": pd.read_csv(T / "E7_oasis_enrichment.csv"),
    "S13_3class_all_classifiers": pd.read_csv(T / "E2_oasis3_all_classifiers.csv"),
    "S14_3class_wilcoxon": pd.read_csv(T / "E2_oasis3_wilcoxon_holm.csv"),
    "S15_3class_networks": pd.read_csv(T / "E3_oasis3_dl_baselines.csv"),
    "S16_3class_per_class": pd.read_csv(T / "E2_oasis3_aclwoa_per_class.csv"),
    "S17_WOA_C3_all_suites": pd.concat([pd.read_csv(T / "E4b_woa_c3_wtl.csv").assign(table="win/tie/loss (Mann-Whitney, Holm over 2 pairs per function)"),
                                       pd.read_csv(T / "E4b_woa_c3_wilcoxon.csv").assign(table="Wilcoxon on per-function mean errors"),
                                       pd.DataFrame([dict(suite=k, **{f"rank14_{a}": v[a] for a in ("ACL-WOA", "WOA+C3")})
                                                     for k, v in json.load(open(T / "E4b_ranks_with_woa_c3_among_14.json")).items()]).assign(table="mean rank among 14 algorithms")]),
    "S18_ablation_SVM_first_run": pd.read_csv(T / "E4_oasis_ablation_SVM_repeat0.csv"),
    "S19_sensitivity_SVM_repeat0": pd.read_csv(T / "E5_oasis_sensitivity_SVM_repeat0.csv"),
    "S20_CEC_official_budget": pd.concat([
        pd.DataFrame([dict(algo=a, mean_rank_10000D=v) for a, v in json.load(open(T / "E1off_numbers.json"))["ranks"].items()]).assign(table="mean Friedman rank, CEC2017 D=30, 10000*D"),
        pd.read_csv(T / "E1off_wtl.csv").assign(table="win/tie/loss of ACL-WOA (Mann-Whitney, Holm)"),
        pd.read_csv(T / "E1off_wilcoxon_holm.csv").assign(table="Wilcoxon on per-function mean errors, Holm"),
        pd.DataFrame([json.load(open(T / "E1off_numbers.json"))["acl_vs_woac3"]]).assign(table="ACL-WOA vs WOA + C3 (same seeds)")]),
    "S21_CEC_official_mean_sd": pd.read_csv(T / "E1off_mean_sd.csv"),
}
readme = pd.DataFrame({"sheet": list(sheets), "content": [
    "Table S1. Feature selection on single-backbone and fused embeddings (ACL-WOA vs all features; XGBoost).",
    "Table S2. One-at-a-time sensitivity of ACL-WOA (15 folds x 2 seeds; XGBoost). inner_fitness is Eq. 21 (lower is better).",
    "Table S3. All selectors with each final classifier (SVM, XGBoost, MLP).",
    "Table S4. Subject-level BA per method over 15 folds: naive t-interval and Nadeau-Bengio corrected interval (test/train = 0.25).",
    "Table S5. CEC per-function mean, SD and median error (30 runs, MaxFE = 3000*D).",
    "Table S6. CEC per-function Mann-Whitney tests of ACL-WOA vs each baseline (Holm-corrected) and sign (+ ACL-WOA better).",
    "Table S7. ACL-WOA mean rank by CEC2017 function group.",
    "Table S8. Per-class recall and precision of ACL-WOA (pooled subject-level confusion matrix).",
    "Table S9. Wilcoxon signed-rank tests of ACL-WOA vs all methods on OASIS-1 (Holm-corrected) with effect sizes.",
    "Table S10. Mean and SD wall-clock time per CEC run (s) by algorithm; shared Kaggle CPU sessions, so timings are indicative.",
    "Table S11. Agreement between final errors in the per-run CSVs and errors read from the saved convergence curves.",
    "Table S12. Tissue enrichment of Grad-CAM, selected-feature and random-channel maps (mean and 95% CI over 198 subjects).",
    "Table S13. Three-class analysis: all selectors with each final classifier.",
    "Table S14. Three-class analysis: Wilcoxon signed-rank tests of ACL-WOA vs all methods (Holm-corrected).",
    "Table S15. Three-class analysis: end-to-end networks.",
    "Table S16. Three-class analysis: per-class recall and precision of ACL-WOA.",
    "Table S17. WOA + C3 only (Levy step alone) vs ACL-WOA and WOA on all CEC suites (30 runs, same seeds), and its mean rank among all 14 algorithms.",
    "Table S18. First MRI ablation run with the SVM classifier (10 variants, 30 runs each); superseded by Table 9 (XGBoost).",
    "Table S19. First sensitivity run with the SVM classifier on repeat 0 only (10 runs per setting); superseded by Table S2 (XGBoost, 30 runs).",
    "Table S20. CEC2017 D = 30 at the official budget (MaxFE = 10000*D): mean ranks, win/tie/loss, Holm-corrected Wilcoxon tests, and ACL-WOA vs WOA + C3.",
    "Table S21. CEC2017 D = 30 at the official budget: per-function mean, SD and median error (30 runs)."]})
with pd.ExcelWriter(OUT) as w:
    readme.to_excel(w, "README", index=False)
    for k, d in sheets.items():
        d.to_excel(w, k[:31], index=False)
cci.to_csv(T / "S4_corrected_CI.csv", index=False)
print(cci.head(8).to_string())
