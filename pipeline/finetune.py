"""Fine-tune ImageNet-pretrained backbones on training folds; save test predictions (E3/E6) and
GAP embeddings (feature-selection pipeline).

mode e2e : train on role_e2e == train, early-stop on val, predict test        (E3, E6)
mode fsfull (post hoc): train on role_e2e train/val; embed train+val and test (selection on backbone-seen subjects)
mode fs  : train on role_fs == s1train, early-stop on s1val; embed s1train, s2 and test
           (s2 = selector/classifier data the network never saw)

Resumable: a (backbone, mode, level, repeat, fold) whose outputs exist is skipped.

  python -m pipeline.finetune --data prep/oasis_slices.npz --labels prep/subjects.csv \
      --folds prep/folds_subject.csv --backbone resnet50 --mode fs --out results/dl/oasis
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.transforms import v2 as T

BACKBONES = {  # timm identifiers of the ImageNet checkpoints
    "resnet50": "resnet50.tv2_in1k",
    "resnet101": "resnet101.tv2_in1k",
    "convnext_tiny": "convnext_tiny.fb_in1k",
    "densenet121": "densenet121.tv_in1k",
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "vit_b16": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # fixed ImageNet constants: nothing fitted on test


class Slices(Dataset):
    def __init__(self, X, y, train):
        self.X, self.y = X, y
        aug = [T.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1)),
               T.RandomHorizontalFlip(), T.ColorJitter(brightness=0.1, contrast=0.1)] if train else []
        self.tf = T.Compose(aug + [T.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i]).float().div(255.0)[None].expand(3, -1, -1)
        return self.tf(x), int(self.y[i])


def subject_bacc(prob, y, subj):
    df = pd.DataFrame(prob)
    df["s"], df["y"] = subj, y
    g = df.groupby("s").mean(numeric_only=True)
    yp = g.drop(columns="y").values.argmax(1)
    yt = g["y"].values.astype(int)
    rec = [np.mean(yp[yt == c] == c) for c in np.unique(yt)]
    return float(np.mean(rec))


@torch.no_grad()
def infer(model, X, y, bs, device, embed=False):
    model.eval()
    dl = DataLoader(Slices(X, y, False), batch_size=bs, shuffle=False, num_workers=2)
    P, E = [], []
    for xb, _ in dl:
        xb = xb.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = model.forward_head(model.forward_features(xb), pre_logits=True)
            logits = model.get_classifier()(f) if not isinstance(model.get_classifier(), nn.Identity) else f
        P.append(torch.softmax(logits.float(), 1).cpu().numpy())
        if embed:
            E.append(f.float().cpu().numpy().astype(np.float16))
    return np.concatenate(P), (np.concatenate(E) if embed else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--label-col", default="label4")
    ap.add_argument("--folds", required=True)
    ap.add_argument("--backbone", required=True, choices=list(BACKBONES))
    ap.add_argument("--mode", choices=["e2e", "fs", "fsfull"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--repeats", default="0,1,2")
    ap.add_argument("--folds-idx", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--no-pretrained", action="store_true", help="smoke tests only")
    ap.add_argument("--save-model", default="0", help="repeats for which checkpoints are kept (Grad-CAM)")
    ap.add_argument("--max-batches", type=int, default=0, help="smoke tests only")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    d = np.load(a.data, allow_pickle=True)
    X, subj = d["X"], d["subject"].astype(str)
    if "label4" in d.files and a.label_col == "label4":
        y = d["label4"].astype(int)
    else:
        lab = pd.read_csv(a.labels).set_index("subject")[a.label_col]
        y = lab.loc[subj].values.astype(int)
    n_classes = int(y.max()) + 1
    folds = pd.read_csv(a.folds)
    level = folds["level"].iloc[0]
    unit = np.arange(len(X)) if level == "slice" else subj
    role_col = "role_fs" if a.mode == "fs" else "role_e2e"
    tr_role, va_role = ("s1train", "s1val") if a.mode == "fs" else ("train", "val")
    out = Path(a.out) / f"{a.backbone}_{a.mode}_{level}"
    out.mkdir(parents=True, exist_ok=True)

    for r in map(int, a.repeats.split(",")):
        for f in map(int, a.folds_idx.split(",")):
            tag = f"r{r}f{f}"
            if (out / f"{tag}_done.json").exists():
                print("skip", tag)
                continue
            fd = folds[(folds.repeat == r) & (folds.fold == f)]
            fd = fd.assign(unit=fd["unit"].astype(int) if level == "slice" else fd["unit"].astype(str))
            role = pd.Series(fd[role_col].values, index=fd["unit"].values).loc[unit].values
            itr, iva, ite = (np.where(role == k)[0] for k in (tr_role, va_role, "test"))
            torch.manual_seed(1000 * r + f)
            np.random.seed(1000 * r + f)
            model = timm.create_model(BACKBONES[a.backbone], pretrained=not a.no_pretrained,
                                      num_classes=n_classes).to(device)
            cls_w = np.bincount(y[itr], minlength=n_classes).astype(float)
            sw = 1.0 / np.maximum(cls_w[y[itr]], 1)                  # class-balanced sampling
            sampler = WeightedRandomSampler(torch.tensor(sw), num_samples=len(itr), replacement=True)
            dl = DataLoader(Slices(X[itr], y[itr], True), batch_size=a.bs, sampler=sampler, num_workers=2,
                            pin_memory=True, drop_last=True)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
            scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
            crit = nn.CrossEntropyLoss(label_smoothing=0.1)
            best, best_state, wait, log = -1, None, 0, []
            t0 = time.time()
            for ep in range(a.epochs):
                model.train()
                tl, nb = 0.0, 0
                for b, (xb, yb) in enumerate(dl):
                    if a.max_batches and b >= a.max_batches:
                        break
                    xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                    opt.zero_grad(set_to_none=True)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        loss = crit(model(xb), yb)
                    scaler.scale(loss).backward()
                    scaler.step(opt)
                    scaler.update()
                    tl += loss.item()
                    nb += 1
                sched.step()
                pv, _ = infer(model, X[iva], y[iva], 2 * a.bs, device)
                vb = subject_bacc(pv, y[iva], subj[iva])
                log.append(dict(epoch=ep, train_loss=tl / max(1, nb), val_bacc=vb))
                print(f"{a.backbone} {a.mode} {tag} ep{ep} loss {log[-1]['train_loss']:.3f} val_bacc {vb:.3f}", flush=True)
                if vb > best:
                    best, wait = vb, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
                    if wait >= a.patience:
                        break
            train_time = time.time() - t0
            model.load_state_dict(best_state)
            t1 = time.time()
            pt, et = infer(model, X[ite], y[ite], 2 * a.bs, device, embed=a.mode in ("fs", "fsfull"))
            infer_time = time.time() - t1
            pd.DataFrame(pt, columns=[f"p{c}" for c in range(n_classes)]).assign(
                idx=ite, subject=subj[ite], y=y[ite]).to_csv(out / f"{tag}_test_pred.csv", index=False)
            if a.mode == "fsfull":
                # post-hoc variant: selection data = the same subjects the backbone was trained on (train+val)
                itv = np.sort(np.concatenate([itr, iva]))
                _, ef = infer(model, X[itv], y[itv], 2 * a.bs, device, embed=True)
                np.savez_compressed(out / f"{tag}_emb.npz",
                                    s2_X=ef, s2_y=y[itv], s2_subject=subj[itv], s2_idx=itv,
                                    test_X=et, test_y=y[ite], test_subject=subj[ite], test_idx=ite)
            if a.mode == "fs":
                _, e1 = infer(model, X[itr], y[itr], 2 * a.bs, device, embed=True)
                is2 = np.where(role == "s2")[0]
                p2, e2 = infer(model, X[is2], y[is2], 2 * a.bs, device, embed=True)
                np.savez_compressed(out / f"{tag}_emb.npz",
                                    s1_X=e1, s1_y=y[itr], s1_subject=subj[itr], s1_idx=itr,
                                    s2_X=e2, s2_y=y[is2], s2_subject=subj[is2], s2_idx=is2,
                                    test_X=et, test_y=y[ite], test_subject=subj[ite], test_idx=ite)
            if str(r) in a.save_model.split(","):
                torch.save(best_state, out / f"{tag}_model.pt")
            pd.DataFrame(log).to_csv(out / f"{tag}_log.csv", index=False)
            json.dump(dict(backbone=a.backbone, timm=BACKBONES[a.backbone], mode=a.mode, level=level, repeat=r,
                           fold=f, n_train=len(itr), n_val=len(iva), n_test=len(ite), best_val_bacc=best,
                           epochs_run=len(log), train_time_s=train_time, test_infer_time_s=infer_time,
                           device=str(device), gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                           params=sum(p.numel() for p in model.parameters())),
                      open(out / f"{tag}_done.json", "w"), indent=1)


if __name__ == "__main__":
    main()
