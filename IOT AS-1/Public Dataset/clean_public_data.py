"""
clean_public_data.py  -  cleaning pipeline for the public UCI HAR dataset
=========================================================================
Prepares UCI HAR so it lines up column-for-column with our cleaned group data
(Private Dataset/cleaned/combined_group_cleaned.csv).

Dataset: Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L. & Parra, X. (2013)
Human Activity Recognition Using Smartphones [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C54S4K  (CC BY 4.0)

Put this script in the "Public Dataset" folder. It searches below it for the
real UCI HAR folder (the one containing train/ and test/) and skips the Mac
"__MACOSX" junk folder automatically.

Cleaning steps
    1  Locate & load        raw Inertial Signals: total_acc (g) + body_gyro (rad/s),
                            activity labels and subject IDs, for train and test
    2  Integrity checks     shapes match, no missing / infinite values,
                            no duplicated windows, no subject in both splits
    3  Label standardising  numeric labels 1-6 -> same names as our group data
    4  Outlier check        values outside the sensor's physical range are reported
    5  Class balance        windows per activity, per split
    6  Feature extraction   the SAME 30 features as the group data:
                            mean, std, min, max, fftmean for each of the 6 channels
    7  Save                 cleaned CSVs, raw windows for CNN/LSTM, log and plots

Already done by the UCI authors (so NOT repeated here): sampling at 50 Hz,
median + 20 Hz Butterworth noise filtering, 2.56 s windows with 50 % overlap.

Run:  pip install numpy pandas matplotlib
      python clean_public_data.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SEARCH_DIR = "."                         # folder to search for UCI HAR
OUT_DIR = "cleaned"
GROUP_CSV = os.path.join("..", "Private Dataset", "cleaned", "combined_group_cleaned.csv")
DECIMALS = 6
FS = 50

CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
SIGNAL_FILES = ["total_acc_x", "total_acc_y", "total_acc_z",
                "body_gyro_x", "body_gyro_y", "body_gyro_z"]
LABELS = {1: "walking", 2: "walking_upstairs", 3: "walking_downstairs",
          4: "sitting", 5: "standing", 6: "laying"}
ACTIVITIES = list(LABELS.values())
ACC_LIMIT_G, GYRO_LIMIT = 8.0, 34.9     # Galaxy S II sensor limits (+-8 g, +-2000 deg/s)


# ---------------------------------------------------------------- step 1
def find_uci_root(start):
    for root, dirs, files in os.walk(start):
        dirs[:] = [d for d in dirs if d != "__MACOSX" and not d.startswith(".")]
        if {"train", "test"} <= set(dirs) and "activity_labels.txt" in files:
            return root
    raise FileNotFoundError(
        f"UCI HAR not found under '{os.path.abspath(start)}'. It should contain "
        "train/, test/ and activity_labels.txt (unzip both zips).")


def load_split(root, split):
    sig_dir = os.path.join(root, split, "Inertial Signals")
    X = np.stack([np.loadtxt(os.path.join(sig_dir, f"{f}_{split}.txt"))
                  for f in SIGNAL_FILES], axis=-1)                     # (N, 128, 6)
    y = np.loadtxt(os.path.join(root, split, f"y_{split}.txt")).astype(int)
    s = np.loadtxt(os.path.join(root, split, f"subject_{split}.txt")).astype(int)
    return X, y, s


# ---------------------------------------------------------------- step 6
def features(X):
    """Identical to clean_group_data.py, so both datasets share the same 30 columns."""
    out = {}
    fft = np.abs(np.fft.rfft(X, axis=1))
    for stat, v in [("mean", X.mean(1)), ("std", X.std(1)), ("min", X.min(1)), ("max", X.max(1))]:
        for i, ch in enumerate(CHANNELS):
            out[f"{stat}_{ch}"] = v[:, i]
    for i, ch in enumerate(CHANNELS):
        out[f"fftmean_{ch}"] = fft[:, :, i].mean(1)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(os.path.join(OUT_DIR, "plots"), exist_ok=True)
    log = []

    def note(step, check, result):
        log.append({"step": step, "check": check, "result": result})
        print(f"  [{step}] {check}: {result}")

    # 1  locate & load
    root = find_uci_root(SEARCH_DIR)
    print(f"UCI HAR found at: {root}\n")
    data = {}
    for split in ("train", "test"):
        X, y, s = load_split(root, split)
        data[split] = [X, y, s]
        note("1", f"{split} windows loaded", f"{X.shape[0]} windows x {X.shape[1]} samples x {X.shape[2]} channels")

    # official label file vs our mapping
    off = pd.read_csv(os.path.join(root, "activity_labels.txt"), sep=r"\s+", header=None, names=["id", "name"])
    match = all(off.set_index("id")["name"].str.lower()[k] == v for k, v in LABELS.items())
    note("1", "activity_labels.txt matches label mapping", "yes" if match else "NO - check mapping")

    # 2  integrity checks
    for split, (X, y, s) in data.items():
        note("2", f"{split}: labels/subjects/windows same length", str(len(X) == len(y) == len(s)))
        note("2", f"{split}: missing values (NaN)", int(np.isnan(X).sum()))
        note("2", f"{split}: infinite values", int(np.isinf(X).sum()))
        flat = X.reshape(len(X), -1)
        dup = len(flat) - len(np.unique(flat, axis=0))
        note("2", f"{split}: duplicated windows", dup)
        bad_lab = int((~np.isin(y, list(LABELS))).sum())
        note("2", f"{split}: invalid labels", bad_lab)
    overlap = set(data["train"][2]) & set(data["test"][2])
    note("2", "subjects in both train and test", len(overlap) if overlap else "0 (no leakage)")
    note("2", "subjects", f"train {len(set(data['train'][2]))}, test {len(set(data['test'][2]))}")

    # 3  label standardising
    for split in data:
        data[split][1] = np.array([LABELS[i] for i in data[split][1]])
    note("3", "labels converted", "1-6 -> " + ", ".join(ACTIVITIES))

    # 4  outlier check
    for split, (X, _, _) in data.items():
        acc_out = int((np.abs(X[:, :, :3]) > ACC_LIMIT_G).sum())
        gyr_out = int((np.abs(X[:, :, 3:]) > GYRO_LIMIT).sum())
        note("4", f"{split}: values outside sensor range", f"acc {acc_out}, gyro {gyr_out}")
        note("4", f"{split}: acc range (g)", f"{X[:, :, :3].min():.2f} to {X[:, :, :3].max():.2f}")
        note("4", f"{split}: gyro range (rad/s)", f"{X[:, :, 3:].min():.2f} to {X[:, :, 3:].max():.2f}")
        bad = (np.abs(X[:, :, :3]) > ACC_LIMIT_G).any((1, 2)) | (np.abs(X[:, :, 3:]) > GYRO_LIMIT).any((1, 2))
        if bad.any():                                    # drop impossible windows
            data[split] = [a[~bad] for a in data[split]]
        note("4", f"{split}: windows removed", int(bad.sum()))

    # 5  class balance
    bal = pd.DataFrame({sp: pd.Series(data[sp][1]).value_counts() for sp in data}).reindex(ACTIVITIES)
    for act, row in bal.iterrows():
        note("5", f"windows - {act}", f"train {row['train']}, test {row['test']}")
    ax = bal.plot(kind="bar", figsize=(9, 4), width=0.75)
    ax.set_title("UCI HAR - windows per activity"); ax.set_ylabel("windows")
    plt.xticks(rotation=25, ha="right"); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "plots", "uci_class_balance.png"), dpi=130); plt.close()

    # 6  features + 7 save
    for split, (X, y, s) in data.items():
        F = features(X).round(DECIMALS)
        F.insert(0, "activity", y)
        F.insert(0, "subject", s)
        F.to_csv(os.path.join(OUT_DIR, f"uci_{split}_cleaned.csv"), index=False,
                 float_format=f"%.{DECIMALS}f")
        note("6", f"{split}: features saved", f"{F.shape[0]} rows x 30 features")
    np.savez_compressed(os.path.join(OUT_DIR, "uci_windows.npz"),
                        X_train=data["train"][0], y_train=data["train"][1], subject_train=data["train"][2],
                        X_test=data["test"][0], y_test=data["test"][1], subject_test=data["test"][2],
                        channels=np.array(CHANNELS))

    # example signals, one window per activity
    X, y, _ = data["train"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.5), sharex=True)
    t = np.arange(X.shape[1]) / FS
    for a, act in zip(axes.flat, ACTIVITIES):
        w = X[np.where(y == act)[0][0]]
        for i, lab in enumerate(["x", "y", "z"]):
            a.plot(t, w[:, i], lw=0.9, label=lab)
        a.set_title(act); a.set_ylim(-1.2, 2.2)
    axes[0, 0].legend(fontsize=7); fig.supxlabel("time (s)"); fig.supylabel("acceleration (g)")
    fig.suptitle("UCI HAR - one 2.56 s window per activity (total acceleration)")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "plots", "uci_example_windows.png"), dpi=130); plt.close()

    # comparison with our group data, if it has been cleaned already
    if os.path.exists(GROUP_CSV):
        g = pd.read_csv(GROUP_CSV)
        u = pd.read_csv(os.path.join(OUT_DIR, "uci_train_cleaned.csv"))
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for a, col, title in [(axes[0], "mean_acc_x", "Posture: mean acc x (g)"),
                              (axes[1], "std_acc_x", "Movement: std acc x (g)")]:
            pos = np.arange(len(ACTIVITIES))
            a.bar(pos - 0.2, u.groupby("activity")[col].mean().reindex(ACTIVITIES), 0.4, label="UCI HAR")
            a.bar(pos + 0.2, g.groupby("activity")[col].mean().reindex(ACTIVITIES), 0.4, label="Our group")
            a.set_xticks(pos); a.set_xticklabels([x.replace("walking_", "w_") for x in ACTIVITIES], rotation=25)
            a.set_title(title); a.legend()
        fig.suptitle("Feature comparison - UCI HAR (waist) vs our data (front pocket)")
        plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "plots", "uci_vs_group.png"), dpi=130); plt.close()
        same_cols = list(u.columns) == list(g.columns)
        note("7", "columns identical to group dataset", str(same_cols))
    else:
        note("7", "group comparison", f"skipped - '{GROUP_CSV}' not found")

    pd.DataFrame(log).to_csv(os.path.join(OUT_DIR, "uci_cleaning_log.csv"), index=False)
    print(f"\nSaved to '{OUT_DIR}/'.")


if __name__ == "__main__":
    main()
