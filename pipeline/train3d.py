"""3D end-to-end baseline: a compact 3D ResNet-18-style network trained from scratch on whole-brain volumes.

Same subject-level folds and roles as the 2D end-to-end networks (role_e2e: train / val for early stopping / test),
same optimiser family and label smoothing.  Writes r{r}f{f}_test_pred.csv and r{r}f{f}_done.json in the format used
by finetune.py, so the analysis treats it like the other end-to-end networks.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm3d(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm3d(cout)
        self.sc = (nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), nn.BatchNorm3d(cout))
                   if stride != 1 or cin != cout else nn.Identity())

    def forward(self, x):
        h = F.relu(self.b1(self.c1(x)))
        return F.relu(self.b2(self.c2(h)) + self.sc(x))


class ResNet3D(nn.Module):
    def __init__(self, n_classes, w=(24, 48, 96, 192), drop=0.3):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv3d(1, w[0], 5, 2, 2, bias=False), nn.BatchNorm3d(w[0]), nn.ReLU())
        layers, cin = [], w[0]
        for i, c in enumerate(w):
            layers += [Block(cin, c, 1 if i == 0 else 2), Block(c, c, 1)]
            cin = c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(cin, n_classes))

    def forward(self, x):
        return self.head(F.adaptive_avg_pool3d(self.body(self.stem(x)), 1).flatten(1))


def augment(x, rng):
    """x: (B,1,D,H,W) on GPU. Left-right flip, shifts of up to 4 voxels, intensity scale and noise."""
    if rng.random() < 0.5:
        x = torch.flip(x, dims=[2])  # axis 0 of the T88 volume is left-right
    sh = [int(rng.integers(-4, 5)) for _ in range(3)]
    x = torch.roll(x, shifts=sh, dims=[2, 3, 4])
    x = x * float(rng.uniform(0.9, 1.1)) + 0.02 * torch.randn_like(x)
    return x


def predict(model, X, idx, device, bs=8):
    model.eval(); out = []
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        for s in range(0, len(idx), bs):
            xb = torch.from_numpy(X[idx[s:s + bs]].astype(np.float32))[:, None].to(device)
            out.append(torch.softmax(model(xb).float(), 1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--labels", required=True)
    ap.add_argument("--label-col", default="label4"); ap.add_argument("--folds", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--repeats", default="0,1,2"); ap.add_argument("--folds-idx", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--bs", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--max-batches", type=int, default=0, help="smoke tests only")
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = np.load(a.data, allow_pickle=True); X, subj = d["X"], d["subject"].astype(str)
    lab = pd.read_csv(a.labels); col = "subject" if "subject" in lab.columns else "ID"
    y = lab.set_index(col).loc[subj, a.label_col].values.astype(int)
    n_classes = int(y.max()) + 1
    folds = pd.read_csv(a.folds)
    out = Path(a.out) / "cnn3d_e2e_subject"; out.mkdir(parents=True, exist_ok=True)
    pos = {s: i for i, s in enumerate(subj)}
    for r in map(int, a.repeats.split(",")):
        for f in map(int, a.folds_idx.split(",")):
            tag = f"r{r}f{f}"
            if (out / f"{tag}_done.json").exists():
                print("skip", tag); continue
            fr = folds[(folds.repeat == r) & (folds.fold == f)]
            get = lambda role: np.array([pos[u] for u in fr[fr.role_e2e == role].unit if u in pos])
            itr, iva, ite = get("train"), get("val"), get("test")
            seed = 1000 * r + f; torch.manual_seed(seed); rng = np.random.default_rng(seed)
            model = ResNet3D(n_classes).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
            scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
            best, best_state, wait, t0, ep_run = -1, None, 0, time.time(), 0
            for ep in range(a.epochs):
                model.train(); perm = rng.permutation(itr)
                for b, s in enumerate(range(0, len(perm), a.bs)):
                    if a.max_batches and b >= a.max_batches: break
                    bi = perm[s:s + a.bs]
                    xb = augment(torch.from_numpy(X[bi].astype(np.float32))[:, None].to(device), rng)
                    yb = torch.from_numpy(y[bi]).to(device)
                    with torch.autocast(device.type, enabled=device.type == "cuda"):
                        loss = F.cross_entropy(model(xb), yb, label_smoothing=0.1)
                    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
                sched.step(); ep_run = ep + 1
                pv = predict(model, X, iva, device)
                ba = balanced_accuracy_score(y[iva], pv.argmax(1))
                if ba > best:
                    best, wait = ba, 0; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    wait += 1
                    if wait >= a.patience: break
            train_time = time.time() - t0
            model.load_state_dict(best_state)
            t1 = time.time(); pt = predict(model, X, ite, device); inf = time.time() - t1
            pd.DataFrame({**{f"p{c}": pt[:, c] for c in range(n_classes)}, "idx": ite, "subject": subj[ite], "y": y[ite]}).to_csv(out / f"{tag}_test_pred.csv", index=False)
            json.dump(dict(backbone="cnn3d", timm="none (3D ResNet-18-style, from scratch)", mode="e2e", level="subject", repeat=r, fold=f,
                           n_train=len(itr), n_val=len(iva), n_test=len(ite), best_val_bacc=float(best), epochs_run=ep_run,
                           train_time_s=train_time, test_infer_time_s=inf, device=str(device),
                           gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                           params=int(sum(p.numel() for p in model.parameters()))), open(out / f"{tag}_done.json", "w"), indent=1)
            print(f"{tag}: val BA {best:.3f} | test subject BA {balanced_accuracy_score(y[ite], pt.argmax(1)):.3f} | {ep_run} epochs, {train_time:.0f} s", flush=True)


if __name__ == "__main__":
    main()
