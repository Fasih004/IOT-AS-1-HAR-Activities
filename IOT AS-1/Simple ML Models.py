"""  Simple ML Models.py  -  Tasks 5 & 6: build, train and test simple ML models
========================================================================
Models
    Random Forest  - 300 decision trees that vote; robust, no scaling needed,
                     shows which features matter most
    SVM (RBF)      - finds the boundaries that best separate the activities;
                     the model family used in the original UCI HAR paper
    kNN (k = 5)    - labels a window by its 5 most similar training windows;
                     simple distance-based baseline
    Decision Tree  - a single tree of if/then rules; shows why a forest of
                     trees beats one tree
    (SVM and kNN use standardised features; scaler fitted on training data only)
Experiments
    A  Train on UCI train  -> test on UCI test      (does the model work?)
    B  Train on UCI train  -> test on our group     (does it transfer to our phones/pocket?)
    C  Leave-one-participant-out on our group data  (train on 3 of us, test on the 4th)
    D  Train on UCI train + 3 of us -> test on the 4th  (does adding our data help?) """
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

UCI_TRAIN = os.path.join("Public Dataset", "cleaned", "uci_train_cleaned.csv")
UCI_TEST = os.path.join("Public Dataset", "cleaned", "uci_test_cleaned.csv")
GROUP = os.path.join("Private Dataset", "cleaned", "combined_group_cleaned.csv")
OUT = "Simple ML Model Results"
SEED = 42

ACTIVITIES = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]
SHORT = ["walk", "up", "down", "sit", "stand", "lay"]


def models():
    return {
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
        "SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")),
        "kNN": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
    }


TAG = {"Random Forest": "RF", "SVM": "SVM", "kNN": "kNN", "Decision Tree": "DT"}


def split_xy(df):
    return df.drop(columns=["subject", "activity"]), df["activity"].values


def save_cm(y, p, title, fname):
    cm = confusion_matrix(y, p, labels=ACTIVITIES, normalize="true")
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ConfusionMatrixDisplay(cm, display_labels=SHORT).plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, fname), dpi=140); plt.close(fig)


def score(rows, exp, model, test, y, p):
    rows.append({"experiment": exp, "model": model, "tested_on": test,
                 "accuracy": round(accuracy_score(y, p), 4),
                 "macro_F1": round(f1_score(y, p, average="macro", labels=ACTIVITIES), 4),
                 "windows": len(y)})


def main():
    os.makedirs(OUT, exist_ok=True)
    utr, ute, grp = pd.read_csv(UCI_TRAIN), pd.read_csv(UCI_TEST), pd.read_csv(GROUP)
    assert list(utr.columns) == list(grp.columns), "UCI and group columns differ - re-run cleaning"
    Xtr, ytr = split_xy(utr); Xte, yte = split_xy(ute); Xg, yg = split_xy(grp)
    sg = grp["subject"].values
    print(f"UCI train {len(utr)}, UCI test {len(ute)}, group {len(grp)} windows, {Xtr.shape[1]} features\n")

    rows, per_part = [], []

    # ---------------- A + B: train on UCI only
    for name, m in models().items():
        m.fit(Xtr, ytr)
        tag = TAG[name]
        for exp, test, X, y in [("A", "UCI test", Xte, yte), ("B", "Our group", Xg, yg)]:
            p = m.predict(X)
            score(rows, exp, name, test, y, p)
            save_cm(y, p, f"{exp}: {name} trained on UCI, tested on {test}", f"cm_{exp}_{tag}.png")
            with open(os.path.join(OUT, f"report_{exp}_{tag}.txt"), "w") as fh:
                fh.write(f"{name} - trained on UCI train - tested on {test}\n\n")
                fh.write(classification_report(y, p, labels=ACTIVITIES, zero_division=0))
            if exp == "B":
                for pid in sorted(set(sg)):
                    mk = sg == pid
                    per_part.append({"experiment": "B (UCI only)", "model": name, "participant": pid,
                                     "accuracy": round(accuracy_score(y[mk], p[mk]), 4)})
        if name == "Random Forest":
            imp = pd.Series(m.feature_importances_, Xtr.columns).sort_values()
            imp.sort_values(ascending=False).to_csv(os.path.join(OUT, "rf_feature_importance.csv"))
            ax = imp.tail(15).plot(kind="barh", figsize=(7, 5), color="#2b6cb0")
            ax.set_title("Random Forest - 15 most important features (trained on UCI)")
            plt.tight_layout(); plt.savefig(os.path.join(OUT, "rf_feature_importance.png"), dpi=140); plt.close()

    # ---------------- C + D: leave one participant out
    for exp, desc in [("C", "trained on 3 of us"), ("D", "trained on UCI + 3 of us")]:
        for name in models():
            all_y, all_p = [], []
            for pid in sorted(set(sg)):
                tr, te = sg != pid, sg == pid
                Xfit, yfit = Xg[tr], yg[tr]
                if exp == "D":
                    Xfit = pd.concat([Xtr, Xfit]); yfit = np.concatenate([ytr, yfit])
                m = models()[name].fit(Xfit, yfit)
                p = m.predict(Xg[te])
                all_y.append(yg[te]); all_p.append(p)
                per_part.append({"experiment": f"{exp} ({desc})", "model": name, "participant": pid,
                                 "accuracy": round(accuracy_score(yg[te], p), 4)})
            y, p = np.concatenate(all_y), np.concatenate(all_p)
            score(rows, exp, name, "Our group (left-out person)", y, p)
            save_cm(y, p, f"{exp}: {name} {desc}, tested on the 4th", f"cm_{exp}_{TAG[name]}.png")

    # ---------------- save + print
    res = pd.DataFrame(rows); res.to_csv(os.path.join(OUT, "accuracy_summary.csv"), index=False)
    pp = pd.DataFrame(per_part); pp.to_csv(os.path.join(OUT, "accuracy_per_participant.csv"), index=False)

    pd.set_option("display.width", 200)
    print("RESULTS\n", res.to_string(index=False))
    print("\nACCURACY PER PARTICIPANT\n",
          pp.pivot_table(index=["experiment", "model"], columns="participant", values="accuracy").round(3).to_string())

    labels = {"A": "A: UCI → UCI test", "B": "B: UCI → our group",
              "C": "C: 3 of us → 4th", "D": "D: UCI + 3 of us → 4th"}
    piv = res.pivot(index="experiment", columns="model", values="accuracy")[list(TAG)].rename(index=labels)
    ax = piv.plot(kind="bar", figsize=(11, 4.8), width=0.8, ylim=(0, 1.08))
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=7)
    ax.set_ylabel("accuracy"); ax.set_xlabel(""); ax.set_title("ML model accuracy by experiment")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "accuracy_comparison.png"), dpi=140); plt.close()
    print(f"\nAll results saved in '{OUT}/'.")


if __name__ == "__main__":
    main()
