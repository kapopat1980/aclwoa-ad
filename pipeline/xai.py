"""E7: Grad-CAM and selected-feature activation maps, with a tissue-enrichment analysis.

For ResNet-50 (fs mode, repeat 0) and each fold:
  * Grad-CAM (layer4) for the predicted class
  * selected-feature map: mean ReLU activation of the layer4 channels whose GAP features
    ACL-WOA selected (indices < 2048 of the fused vector), upsampled to 224 x 224
  * null map: the same number of randomly drawn channels (20 draws), to test whether the
    selected channels are spatially different from arbitrary channels
  * enrichment of each map in FSL-FAST tissue classes (OASIS FSL_SEG: 1 CSF, 2 GM, 3 WM):
    E_t = (energy fraction inside tissue t) / (area fraction of tissue t), within the brain mask.
    E_t > 1 means the map concentrates on tissue t more than its area alone would predict.
This is descriptive.  We do not claim that a map 'localises' AD pathology.

Outputs: <out>/xai_enrichment.csv, <out>/gradcam_panels.png (300 dpi)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import timm  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.finetune import BACKBONES, MEAN, STD  # noqa: E402

TISSUE = {1: "CSF", 2: "GM", 3: "WM"}
CLASS_NAMES = ["Non-demented", "Very mild", "Mild", "Moderate"]


def prep(x, device):
    t = torch.from_numpy(x).float().div(255)[None, None].expand(1, 3, -1, -1).clone()
    m = torch.tensor(MEAN)[None, :, None, None]
    s = torch.tensor(STD)[None, :, None, None]
    return ((t - m) / s).to(device)


def maps_for(model, x, sel, rng, n_null=20):
    acts = {}
    h = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    xin = x.requires_grad_(False)
    logits = model(xin)
    A = acts["a"]
    A.retain_grad()
    c = int(logits.argmax(1))
    model.zero_grad()
    logits[0, c].backward()
    w = A.grad.mean((2, 3), keepdim=True)
    cam = Fn.relu((w * A).sum(1, keepdim=True))
    up = lambda z: Fn.interpolate(z, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    Ar = Fn.relu(A.detach())
    selmap = up(Ar[:, sel].mean(1, keepdim=True)) if len(sel) else np.zeros(x.shape[-2:])
    nulls = [up(Ar[:, rng.choice(A.shape[1], len(sel), replace=False)].mean(1, keepdim=True)) for _ in range(n_null)]
    h.remove()
    return up(cam), selmap, nulls, c, torch.softmax(logits, 1)[0].detach().cpu().numpy()


def enrichment(m, seg):
    brain = seg > 0
    m = np.clip(m, 0, None) * brain
    tot = m.sum() + 1e-12
    out = {}
    for t, name in TISSUE.items():
        area = (seg == t).sum() / max(brain.sum(), 1)
        out[name] = (m[seg == t].sum() / tot) / area if area > 0 else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--dl", required=True, help="results/dl/<dataset>")
    ap.add_argument("--masks", required=True, help="results/fs/<dataset>/e2 folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-classes", type=int, default=4)
    ap.add_argument("--max-slices", type=int, default=400, help="per fold, for the enrichment statistics")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(a.data, allow_pickle=True)
    X, SEG = d["X"], d["seg"]
    rank = d["slice_rank"]
    masks = pd.concat([pd.read_csv(p) for p in Path(a.masks).glob("masks_shard*.csv")])
    rng = np.random.default_rng(0)
    rows, panels = [], []
    mdir = Path(a.dl) / "resnet50_fs_subject"
    for ck in sorted(mdir.glob("r0f*_model.pt")):
        tag = ck.name.split("_")[0]
        f = int(tag[3:])
        job = masks[masks.job.str.contains(r"\|ACL-WOA\|\|s2\|r0f%ds0$" % f, regex=True)]
        if job.empty:
            print("no ACL-WOA mask for", tag)
            continue
        bits = np.unpackbits(np.frombuffer(bytes.fromhex(job.iloc[0]["hex"]), np.uint8))[: int(job.iloc[0]["n_total"])]
        sel = np.where(bits[:2048])[0]
        model = timm.create_model(BACKBONES["resnet50"], pretrained=False, num_classes=a.n_classes)
        model.load_state_dict(torch.load(ck, map_location="cpu"))
        model.to(device).eval()
        emb = np.load(mdir / f"{tag}_emb.npz", allow_pickle=True)
        test_idx, test_y, test_s = emb["test_idx"], emb["test_y"], emb["test_subject"]
        pick = rng.permutation(len(test_idx))[: a.max_slices]
        for i in pick:
            gi = test_idx[i]
            cam, sm, nulls, c, prob = maps_for(model, prep(X[gi], device), sel, rng)
            e_cam, e_sel = enrichment(cam, SEG[gi]), enrichment(sm, SEG[gi])
            e_null = pd.DataFrame([enrichment(n, SEG[gi]) for n in nulls]).mean().to_dict()
            rows.append(dict(fold=f, idx=gi, subject=test_s[i], y=int(test_y[i]), pred=c, n_sel_r50=len(sel),
                             **{f"gradcam_{k}": v for k, v in e_cam.items()},
                             **{f"selected_{k}": v for k, v in e_sel.items()},
                             **{f"null_{k}": v for k, v in e_null.items()}))
            if rank[gi] == 8 and len([p for p in panels if p[0] == test_y[i]]) < 1:
                panels.append((int(test_y[i]), X[gi], cam, sm, c, prob[c]))
        print(tag, "done; |S_r50| =", len(sel), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "xai_enrichment.csv", index=False)
    if panels:
        panels.sort(key=lambda p: p[0])
        fig, ax = plt.subplots(len(panels), 3, figsize=(7.2, 2.4 * len(panels)), squeeze=False)
        for r_, (yy, img, cam, sm, c, pc) in enumerate(panels):
            for k, (ov, ttl) in enumerate([(None, f"{CLASS_NAMES[yy]} (true)"),
                                           (cam, f"Grad-CAM, pred {CLASS_NAMES[c]} ({pc:.2f})"),
                                           (sm, "Selected-feature map")]):
                ax[r_, k].imshow(img, cmap="gray")
                if ov is not None:
                    ax[r_, k].imshow(ov / (ov.max() + 1e-12), cmap="jet", alpha=0.4)
                ax[r_, k].set_title(ttl, fontsize=7)
                ax[r_, k].axis("off")
        fig.tight_layout()
        fig.savefig(out / "gradcam_panels.png", dpi=300)
    print("wrote", out)


if __name__ == "__main__":
    main()
