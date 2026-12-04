""" Deep Learning Models.py  -  Task 7: deep learning (1D CNN and LSTM) in PyTorch
=======================================================================
Both models read the RAW sensor windows (128 time steps x 6 channels:
acc x/y/z in g, gyro x/y/z in rad/s) and learn their own features.

    CNN   3 x [Conv1d -> BatchNorm -> ReLU -> MaxPool] -> global average -> dense
    LSTM  2-layer LSTM (64 units) reading the window step by step -> dense

Same four experiments as the ML models:
    A  Train on UCI train  -> test on UCI test
    B  Train on UCI train  -> test on our group
    C  Leave-one-participant-out on our group data (train on 3 of us, test the 4th)
    D  Train on UCI train + 3 of us -> test the 4th  """
import argparse
import copy
import os
import random
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import train_test_split

UCI_NPZ = os.path.join("Public Dataset", "cleaned", "uci_windows.npz")
GROUP_NPZ = os.path.join("Private Dataset", "cleaned", "group_windows.npz")
ML_SUMMARY = os.path.join("Simple ML Model Results", "accuracy_summary.csv")
OUT = "Deep Learning Results"
SEED = 42

ACTIVITIES = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]
SHORT = ["walk", "up", "down", "sit", "stand", "lay"]
TO_ID = {a: i for i, a in enumerate(ACTIVITIES)}

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true", help="fewer epochs for a fast check")
ARGS = ap.parse_args()
MAX_EPOCHS = 8 if ARGS.quick else 40
PATIENCE = 3 if ARGS.quick else 6
BATCH = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------- models
class CNN(nn.Module):
    def __init__(self, ch=6, n_cls=6):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.MaxPool1d(2))
        self.features = nn.Sequential(block(ch, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(128, n_cls))

    def forward(self, x):                        # x: (B, 128, 6)
        h = self.features(x.transpose(1, 2))     # (B, 128, 16)
        return self.head(h.mean(dim=2))


class LSTM(nn.Module):
    def __init__(self, ch=6, n_cls=6, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(ch, hidden, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(hidden, n_cls))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


MODELS = {"CNN": CNN, "LSTM": LSTM}


# ----------------------------------------------------------------- training
def to_loader(X, y, shuffle):
    ds = torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long))
    return torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=shuffle)


def predict(model, X):
    model.eval(); out = []
    with torch.no_grad():
        for xb, _ in to_loader(X, np.zeros(len(X), dtype=int), False):
            out.append(model(xb.to(DEVICE)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def fit_predict(name, Xtr, ytr, Xtest_list, curve_tag=None, curves=None):
    """Train one model on (Xtr, ytr); return predictions for every array in Xtest_list."""
    set_seed()
    mu, sd = Xtr.mean((0, 1), keepdims=True), Xtr.std((0, 1), keepdims=True) + 1e-8   # training statistics only
    norm = lambda a: (a - mu) / sd
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.15, random_state=SEED, stratify=ytr)
    tl, vl = to_loader(norm(Xa), ya, True), to_loader(norm(Xv), yv, False)

    model = MODELS[name]().to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, wait, hist = 1e9, None, 0, []
    for ep in range(MAX_EPOCHS):
        model.train(); tr_loss = 0
        for xb, yb in tl:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            tr_loss += loss.item() * len(xb)
        model.eval(); vloss = vcorrect = 0
        with torch.no_grad():
            for xb, yb in vl:
                o = model(xb.to(DEVICE)); yb = yb.to(DEVICE)
                vloss += loss_fn(o, yb).item() * len(xb); vcorrect += (o.argmax(1) == yb).sum().item()
        vloss /= len(Xv); hist.append((tr_loss / len(Xa), vloss, vcorrect / len(Xv)))
        if vloss < best - 1e-4:
            best, best_state, wait = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    if curves is not None and curve_tag:
        curves[curve_tag] = hist
    return [predict(model, norm(X)) for X in Xtest_list]


# ----------------------------------------------------------------- helpers
def save_cm(y, p, title, fname):
    cm = confusion_matrix(y, p, labels=range(6), normalize="true")
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ConfusionMatrixDisplay(cm, display_labels=SHORT).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(title, fontsize=10); ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, fname), dpi=140); plt.close(fig)


def score(rows, exp, model, test, y, p):
    rows.append({"experiment": exp, "model": model, "tested_on": test,
                 "accuracy": round(accuracy_score(y, p), 4),
                 "macro_F1": round(f1_score(y, p, average="macro", labels=range(6)), 4), "windows": len(y)})


def main():
    t0 = time.time()
    os.makedirs(OUT, exist_ok=True)
    u, g = np.load(UCI_NPZ, allow_pickle=True), np.load(GROUP_NPZ, allow_pickle=True)
    Xtr, ytr = u["X_train"].astype(np.float32), np.array([TO_ID[a] for a in u["y_train"]])
    Xte, yte = u["X_test"].astype(np.float32), np.array([TO_ID[a] for a in u["y_test"]])
    Xg, yg = g["X"].astype(np.float32), np.array([TO_ID[str(a)] for a in g["y"]])
    sg = np.array([str(s) for s in g["subject"]])
    assert Xtr.shape[1:] == Xg.shape[1:] == (128, 6), "window shapes differ - re-run the cleaning scripts"
    print(f"Device: {DEVICE} | UCI train {len(Xtr)}, UCI test {len(Xte)}, group {len(Xg)} windows"
          f"{'  [QUICK MODE]' if ARGS.quick else ''}\n")

    rows, per_part, curves = [], [], {}

    # ---- A + B
    for name in MODELS:
        pA, pB = fit_predict(name, Xtr, ytr, [Xte, Xg], f"{name} (UCI train)", curves)
        for exp, test, y, p in [("A", "UCI test", yte, pA), ("B", "Our group", yg, pB)]:
            score(rows, exp, name, test, y, p)
            save_cm(y, p, f"{exp}: {name} trained on UCI, tested on {test}", f"cm_{exp}_{name}.png")
            with open(os.path.join(OUT, f"report_{exp}_{name}.txt"), "w") as fh:
                fh.write(f"{name} - trained on UCI train - tested on {test}\n\n")
                fh.write(classification_report(y, p, labels=range(6), target_names=ACTIVITIES, zero_division=0))
        for pid in sorted(set(sg)):
            m = sg == pid
            per_part.append({"experiment": "B (UCI only)", "model": name, "participant": pid,
                             "accuracy": round(accuracy_score(yg[m], pB[m]), 4)})
        print(f"[A/B] {name} done  ({time.time() - t0:.0f}s)")

    # ---- C + D
    for exp, desc in [("C", "trained on 3 of us"), ("D", "trained on UCI + 3 of us")]:
        for name in MODELS:
            ys, ps = [], []
            for pid in sorted(set(sg)):
                tr, te = sg != pid, sg == pid
                Xfit, yfit = Xg[tr], yg[tr]
                if exp == "D":
                    Xfit, yfit = np.concatenate([Xtr, Xfit]), np.concatenate([ytr, yfit])
                p = fit_predict(name, Xfit, yfit, [Xg[te]])[0]
                ys.append(yg[te]); ps.append(p)
                per_part.append({"experiment": f"{exp} ({desc})", "model": name, "participant": pid,
                                 "accuracy": round(accuracy_score(yg[te], p), 4)})
            y, p = np.concatenate(ys), np.concatenate(ps)
            score(rows, exp, name, "Our group (left-out person)", y, p)
            save_cm(y, p, f"{exp}: {name} {desc}, tested on the 4th", f"cm_{exp}_{name}.png")
            print(f"[{exp}] {name} done  ({time.time() - t0:.0f}s)")

    # ---- save
    res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, "accuracy_summary.csv"), index=False)
    pp = pd.DataFrame(per_part); pp.to_csv(os.path.join(OUT, "accuracy_per_participant.csv"), index=False)
    pd.set_option("display.width", 200)
    print("\nRESULTS\n", res.to_string(index=False))
    print("\nACCURACY PER PARTICIPANT\n",
          pp.pivot_table(index=["experiment", "model"], columns="participant", values="accuracy").round(3).to_string())

    # training curves
    fig, axes = plt.subplots(1, len(curves), figsize=(5.5 * len(curves), 4), squeeze=False)
    for a, (tag, h) in zip(axes[0], curves.items()):
        h = np.array(h)
        a.plot(h[:, 0], label="train loss"); a.plot(h[:, 1], label="validation loss")
        a.set_title(tag); a.set_xlabel("epoch"); a.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "training_curves.png"), dpi=140); plt.close()

    # ML vs DL
    lab = {"A": "A: UCI → UCI test", "B": "B: UCI → our group", "C": "C: 3 of us → 4th", "D": "D: UCI + 3 of us → 4th"}
    allres = res
    if os.path.exists(ML_SUMMARY):
        allres = pd.concat([pd.read_csv(ML_SUMMARY), res], ignore_index=True)
    order = [m for m in ["Random Forest", "SVM", "kNN", "Decision Tree", "CNN", "LSTM"] if m in set(allres.model)]
    piv = allres.pivot(index="experiment", columns="model", values="accuracy")[order]
    piv.rename(index=lab).round(4).to_csv(os.path.join(OUT, "ml_vs_dl_table.csv"))
    ax = piv.rename(index=lab).plot(kind="bar", figsize=(12, 5), width=0.85, ylim=(0, 1.1),
                                    color=["#7aa6d6", "#4f86c6", "#2b6cb0", "#a9c4e4", "#e07b39", "#b8541c"][:len(order)])
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    ax.set_ylabel("accuracy"); ax.set_xlabel(""); ax.set_title("Machine learning vs deep learning, by experiment")
    ax.legend(ncol=3, fontsize=8); plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "ml_vs_dl_comparison.png"), dpi=140); plt.close()
    print(f"\nAll results saved in '{OUT}/'. Total time {(time.time() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
