"""Synthetic stand-in for OASIS-1 (directory layout, Analyze format, CSV columns) for smoke tests only."""
import sys, numpy as np, nibabel as nib, pandas as pd, cv2
from pathlib import Path
root = Path(sys.argv[1]); kag = Path(sys.argv[2]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
rng = np.random.default_rng(0)
cdrs = ([0.0]*8 + [0.5]*6 + [1.0]*4 + [2.0]*2)[:n]
rows = []
zz, yy, xx = np.meshgrid(np.arange(176), np.arange(208), np.arange(176), indexing="ij")
for i, cdr in enumerate(cdrs):
    sid = f"OAS1_{i+1:04d}_MR1"
    brain = (((zz-88)/70)**2 + ((yy-104)/85)**2 + ((xx-80)/70)**2) < 1   # axis2 = SI, lower part inferior
    vent = (((zz-88)/(8+6*cdr))**2 + ((yy-110)/20)**2 + ((xx-95)/12)**2) < 1
    v = (brain * (100 + 20*rng.normal(size=brain.shape))).astype(np.float32); v[vent] = 10; v[~brain] = 0
    seg = np.where(brain, 2, 0).astype(np.uint8); seg[vent] = 1
    d = root / f"disc1/{sid}/PROCESSED/MPRAGE/T88_111"; d.mkdir(parents=True, exist_ok=True)
    nib.save(nib.AnalyzeImage(v[..., None], np.eye(4)), str(d / f"{sid}_mpr_n4_anon_111_t88_masked_gfc.img"))
    s = root / f"disc1/{sid}/FSL_SEG"; s.mkdir(parents=True, exist_ok=True)
    nib.save(nib.AnalyzeImage(seg[..., None], np.eye(4)), str(s / f"{sid}_mpr_n4_anon_111_t88_masked_gfc_fseg.img"))
    rows.append(dict(ID=sid, **{"M/F": "F"}, Hand="R", Age=int(rng.integers(62, 90)), Educ=3, SES=2, MMSE=28-4*cdr,
                     CDR=cdr, eTIV=1500, nWBV=0.75, ASF=1.2, Delay=np.nan))
    # Kaggle-like JPEGs: 8 axial slices per subject, 176 wide x 208 tall, class folders
    cls = {0.0: "NonDemented", 0.5: "VeryMildDemented", 1.0: "MildDemented", 2.0: "ModerateDemented"}[cdr]
    kd = kag / "train" / cls; kd.mkdir(parents=True, exist_ok=True)
    nz = np.nonzero(v.sum((0, 1)))[0]
    for j, z in enumerate(np.linspace(nz[0]+20, nz[-1]-20, 8).astype(int)):
        sl = np.rot90(v[:, :, z]); sl = (255*np.clip(sl/np.percentile(v[v>0], 99.5), 0, 1)).astype(np.uint8)
        cv2.imwrite(str(kd / f"{cls}_{i}_{j}.jpg"), sl)
pd.DataFrame(rows + [dict(ID="OAS1_0001_MR2", Age=70, CDR=0.0, Delay=30)]).to_csv(root / "oasis_cross-sectional.csv", index=False)
print("synthetic OASIS written:", len(rows))
