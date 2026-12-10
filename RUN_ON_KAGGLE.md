# Running the experiments on Kaggle

Everything is **resumable**: if a session hits the 12-hour limit, start a new one and re-run the same
script. Finished jobs are skipped. Time estimates are for one T4 GPU. With "GPU T4 x2", run two
halves in parallel as shown.

## 0. One-time setup

1. **OASIS-1 access.** Accept the OASIS Data Use Agreement at oasis-brains.org (OASIS-1 cross-sectional).
   You need the 12 disc archives (`oasis_cross-sectional_disc1.tar.gz` … `disc12`) and
   `oasis_cross-sectional.csv`.
   - **Option A (simplest):** download on your PC, extract, and upload the extracted folders plus the CSV
     as a **private** Kaggle dataset named `oasis1-discs`. To keep the upload small (about 2.5 GB instead
     of about 18 GB), keep only the `PROCESSED/MPRAGE/T88_111/*_t88_masked_gfc.*` and `FSL_SEG/*_fseg.*`
     files.
   - **Option B:** run `DOWNLOAD=1 bash kaggle/01_prepare.sh` with Internet on. It streams the discs from
     the OASIS download server and keeps only the files needed. This only works if those URLs still
     serve the archives directly.
2. **Kaggle 4-class dataset.** Add `tourist55/alzheimers-dataset-4-class-of-images` as an input.
3. **Code.** Upload this repository folder as a private Kaggle dataset named `aclwoa-ad-code`.
4. Create a notebook: Accelerator **GPU T4 x2**, Internet **On**, inputs = the three datasets above.

Each session starts with:
```bash
!bash /kaggle/input/aclwoa-ad-code/aclwoa-ad/kaggle/00_setup.sh
```
From session 2 onward, also attach the **previous session's notebook output** as an input named
`prev-results`. The setup script copies the previous results across.

## 1. Session 1: data preparation (CPU is enough; about 1–2 h)
```bash
!cd /kaggle/working/aclwoa-ad && bash kaggle/01_prepare.sh
```
**Stop here and send me** `prep/oasis/qc_montage.png`, `prep/oasis/subjects.csv` and
`prep/kaggle4/prepare_log.txt`. I need to confirm three things:
- the axial slices really cover the medial temporal lobe (if not, the slice band or SI direction flag needs adjusting);
- the cohort counts per CDR;
- whether the Kaggle images matched OASIS subjects. This decides how E6 is reported.

## 2. Sessions 2–3: fine-tuning (GPU, about 6–9 h)
```bash
!cd /kaggle/working/aclwoa-ad && (GPU=0 PART=a bash kaggle/02_finetune_oasis.sh > log_a.txt 2>&1 &) && GPU=1 PART=b bash kaggle/02_finetune_oasis.sh > log_b.txt 2>&1
```
Then E6 on the Kaggle data (about 3–4 h):
```bash
!cd /kaggle/working/aclwoa-ad && bash kaggle/03_kaggle4.sh
```

## 3. Sessions 3–4: feature selection E2/E4/E5 (GPU, about 8–10 h)
```bash
!cd /kaggle/working/aclwoa-ad && (GPU=0 SHARD=0 N=2 bash kaggle/04_feature_selection.sh > fs0.txt 2>&1 &) && GPU=1 SHARD=1 N=2 bash kaggle/04_feature_selection.sh > fs1.txt 2>&1
!cd /kaggle/working/aclwoa-ad && bash kaggle/05_xai.sh
```

## 4. CEC benchmark E1 (CPU, about 175 CPU-hours in total)
This step needs no data and no GPU, so it can run **in parallel with everything above**. Use Kaggle
CPU notebooks (4 cores each; several can run at once) or any multi-core PC:
```bash
# e.g. 4 Kaggle CPU notebooks, each with a different SHARD
!cd /kaggle/working/aclwoa-ad && SHARD=0 N=4 JOBS=4 bash kaggle/06_cec.sh
```
On a 16-core PC: `JOBS=16 bash kaggle/06_cec.sh`, which takes about 11 h. Shards write separate CSV
files, so you can merge the `results/cec` folders from different machines.

## 5. Return the results
```bash
!cd /kaggle/working/aclwoa-ad && bash kaggle/07_report_and_pack.sh
```
Download `results_for_claude.tgz` from the notebook output and attach it here. Any partial results are
also useful, so send them whenever a stage finishes.

## Reproducibility
- Seeds: folds use 0/1/2; fine-tuning uses 1000·repeat + fold; selectors use 10000·repeat + 100·fold + run;
  CEC runs use 1000·run + 17 (the same seed for every algorithm in a run).
- Every job writes its device, GPU name, timing and parameter count (`*_done.json`), and every result row
  keeps its seed.
