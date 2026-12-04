"""
clean_group_data.py  -  cleaning pipeline: raw Phyphox exports -> cleaned datasets
==================================================================================
Recording setup: Phyphox simple experiment (accelerometer + gyroscope, 100 Hz),
timed run 150 s with 5 s start delay, phone in portrait in the front right
pocket, 4 participants (P01-P04), 6 activities.

Input  (RAW_DIR):  <P>_<activity>_Accelerometer.csv / <P>_<activity>_Gyroscope.csv
Output (OUT_DIR):
    individual/<P>_cleaned.csv        30 features per 2.56 s window, one file per person
    combined_group_cleaned.csv        all participants together
    group_windows.npz                 cleaned raw windows (N,128,6) for CNN/LSTM
    cleaning_log.csv                  what each step changed, per recording
    plots/                            before/after figure for every step

Cleaning steps
    1  Load & standardise   rename Phyphox columns, parse participant/activity
    2  Missing / duplicate  drop blank cells and duplicated timestamps, sort by time
    3  Trim edges           remove first/last 3 s (phone going in/out of pocket)
    4  Spike removal        Hampel filter: points > 5 MAD from rolling median -> interpolated
    5  Resample to 50 Hz    align accelerometer + gyroscope on one clock (matches UCI HAR)
    6  Unit conversion      m/s^2 -> g (UCI HAR units)
    6b Axis alignment       portrait phone: rotate axes so gravity is on x like UCI HAR
    7  Noise filter         median filter + 3rd-order 20 Hz Butterworth (as UCI HAR)
    8  Windowing            128 samples (2.56 s), 50 % overlap (as UCI HAR)
    9  Feature extraction   mean, std, min, max, fftmean for each of 6 channels
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, medfilt

RAW_DIR = "All Raw Files"
OUT_DIR = "cleaned"
FS, WINDOW, STEP = 50, 128, 64
TRIM_S = 3.0
HAMPEL_WIN, HAMPEL_K = 25, 5.0      # rolling window (samples), threshold (MADs)
DECIMALS = 6          # feature CSVs are written as plain decimals (no 4.36E-05 notation)
SPIKE_FLOOR = {"acc": 5.0, "gyro": 2.0}  # min jump from both neighbours (m/s^2, rad/s)
G = 9.80665
CHANNELS = ["acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
ACTIVITIES = ["walking", "walking_upstairs", "walking_downstairs", "sitting", "standing", "laying"]
PLOT_RECORDING = ("P01", "walking")      # recording used for the step-by-step figures

# Step 6b. Your phones were in PORTRAIT, so gravity is on the phone's y axis when
# upright; in UCI HAR (waist, landscape) it is on x. This rotates the axes by 90
# degrees about z so the channels line up with UCI: new x = y, new y = -x, z = z.
# Applied to accelerometer and gyroscope. Set to None to keep the phone's own axes.
AXIS_MAP = {"x": "y", "y": "-x", "z": "z"}


# ---------------------------------------------------------------- step 1
def load_phyphox(path):
    df = pd.read_csv(path)
    if df.shape[1] < 4:                                   # semicolon/decimal-comma export
        df = pd.read_csv(path, sep=";", decimal=",")
    cols = {}
    for c in df.columns:
        lc = c.lower()
        if lc.startswith("time"):
            cols[c] = "t"
        elif "absolute" not in lc:
            m = re.search(r"\b([xyz])\b", lc)
            if m:
                cols[c] = m.group(1)
    df = df.rename(columns=cols)[["t", "x", "y", "z"]]
    return df.apply(pd.to_numeric, errors="coerce")


def parse_name(path):
    m = re.search(r"(P\d+)[_ ](.+?)[_ ](accelerometer|gyroscope)\.csv$",
                  os.path.basename(path), re.I)
    if not m:
        return None
    act = m.group(2).lower().replace(" ", "_").replace("-", "_")
    return m.group(1).upper(), act, m.group(3).lower()


# ---------------------------------------------------------------- steps 2-4
def drop_missing_dupes(df):
    n0 = len(df)
    df = df.dropna()
    n_nan = n0 - len(df)
    n1 = len(df)
    df = df.drop_duplicates("t").sort_values("t").reset_index(drop=True)
    return df, n_nan, n1 - len(df)


def trim(df):
    return df[(df.t >= df.t.iloc[0] + TRIM_S) & (df.t <= df.t.iloc[-1] - TRIM_S)].reset_index(drop=True)


def hampel(df, floor):
    """Flag a point as a spike only if it is far from the rolling median in
    relative terms (K x MAD) AND in absolute terms (floor), so normal fast
    movement such as walking is never mistaken for a glitch."""
    df = df.copy()
    total = 0
    for a in "xyz":
        s = df[a]
        med = s.rolling(HAMPEL_WIN, center=True, min_periods=1).median()
        mad = (s - med).abs().rolling(HAMPEL_WIN, center=True, min_periods=1).median()
        dev = (s - med).abs()
        # a glitch is ONE sample that jumps away from BOTH neighbours; a real foot
        # impact rises and falls over several samples and is kept
        d_prev, d_next = s - s.shift(1), s - s.shift(-1)
        isolated = (np.sign(d_prev) == np.sign(d_next)) & \
                   (np.minimum(d_prev.abs(), d_next.abs()) > floor)
        bad = (dev > HAMPEL_K * 1.4826 * mad.clip(lower=1e-6)) & (dev > floor) & isolated
        total += int(bad.sum())
        df.loc[bad, a] = np.nan
        df[a] = df[a].interpolate(limit_direction="both")
    return df, total


# ---------------------------------------------------------------- steps 5-9
def align_axes(arr):
    if not AXIS_MAP:
        return arr
    idx = {"x": 0, "y": 1, "z": 2}
    out = np.empty_like(arr)
    for tgt, src in AXIS_MAP.items():
        out[:, idx[tgt]] = (-1 if src.startswith("-") else 1) * arr[:, idx[src.lstrip("-")]]
    return out


def butter_filter(sig):
    b, a = butter(3, 20 / (FS / 2), btype="low")
    out = np.empty_like(sig)
    for c in range(sig.shape[1]):
        out[:, c] = filtfilt(b, a, medfilt(sig[:, c], 3))
    return out


def windows(sig):
    n = (len(sig) - WINDOW) // STEP + 1
    return np.stack([sig[i * STEP:i * STEP + WINDOW] for i in range(max(n, 0))])


def features(X):
    out = {}
    fft = np.abs(np.fft.rfft(X, axis=1))
    for stat, v in [("mean", X.mean(1)), ("std", X.std(1)), ("min", X.min(1)), ("max", X.max(1))]:
        for i, ch in enumerate(CHANNELS):
            out[f"{stat}_{ch}"] = v[:, i]
    for i, ch in enumerate(CHANNELS):
        out[f"fftmean_{ch}"] = fft[:, :, i].mean(1)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- plots
def plot_step(title, before, after, fname, labels=("before", "after"), seconds=None):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for (t, y), lab, kw in [(before, labels[0], dict(color="#bbbbbb", lw=0.8)),
                            (after, labels[1], dict(color="#1f5fa8", lw=0.9))]:
        if seconds:
            m = (t >= seconds[0]) & (t <= seconds[1]); t, y = t[m], y[m]
        ax.plot(t, y, label=lab, **kw)
    ax.set_title(title); ax.set_xlabel("time (s)"); ax.legend(loc="upper right")
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "plots", fname), dpi=130); plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(os.path.join(OUT_DIR, "individual"), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, "plots"), exist_ok=True)

    files = {}
    for f in glob.glob(os.path.join(RAW_DIR, "*.csv")):
        p = parse_name(f)
        if p:
            files.setdefault(p[:2], {})[p[2]] = f

    log, per_person, all_X, all_y, all_s = [], {}, [], [], []
    for (pid, act), pair in sorted(files.items()):
        row = {"participant": pid, "activity": act}
        if act not in ACTIVITIES or set(pair) != {"accelerometer", "gyroscope"}:
            row["status"] = "skipped (unknown activity or missing sensor file)"
            log.append(row); continue

        clean = {}
        for sensor, path in pair.items():
            k = "acc" if sensor == "accelerometer" else "gyro"
            raw = load_phyphox(path)                                   # 1
            row[f"{k}_rows_raw"] = len(raw)
            row[f"{k}_rate_hz"] = round(1 / np.nanmedian(np.diff(raw.t)), 1)
            row[f"{k}_max_gap_s"] = round(float(np.nanmax(np.diff(raw.t.dropna()))), 3)
            d, n_nan, n_dup = drop_missing_dupes(raw)                  # 2
            row[f"{k}_missing_removed"], row[f"{k}_duplicates_removed"] = n_nan, n_dup
            d_trim = trim(d)                                           # 3
            row[f"{k}_rows_trimmed"] = len(d) - len(d_trim)
            d_sp, n_sp = hampel(d_trim, SPIKE_FLOOR[k])                # 4
            row[f"{k}_spikes_fixed"] = n_sp
            clean[k] = d_sp
            if (pid, act) == PLOT_RECORDING and k == "acc":
                plot_step("Step 3 - trimming start and end (phone x axis, m/s^2)", (d.t.values, d.x.values),
                          (d_trim.t.values, d_trim.x.values), "step3_trim.png", ("removed", "kept"))
                plot_step("Step 4 - spike removal, Hampel filter (phone x axis, m/s^2)", (d_trim.t.values, d_trim.x.values),
                          (d_sp.t.values, d_sp.x.values), "step4_spikes.png")

        t0 = max(clean["acc"].t.iloc[0], clean["gyro"].t.iloc[0])     # 5
        t1 = min(clean["acc"].t.iloc[-1], clean["gyro"].t.iloc[-1])
        grid = np.arange(t0, t1, 1 / FS)
        acc = np.column_stack([np.interp(grid, clean["acc"].t, clean["acc"][a]) for a in "xyz"])
        gyr = np.column_stack([np.interp(grid, clean["gyro"].t, clean["gyro"][a]) for a in "xyz"])
        acc_g = acc / G                                                # 6
        acc_g, gyr = align_axes(acc_g), align_axes(gyr)                # 6b
        sig = butter_filter(np.hstack([acc_g, gyr]))                   # 7
        W = windows(sig)                                               # 8
        F = features(W)                                                # 9
        F.insert(0, "activity", act); F.insert(0, "subject", pid)
        per_person.setdefault(pid, []).append(F)
        all_X.append(W); all_y += [act] * len(W); all_s += [pid] * len(W)
        row.update(seconds_clean=round(t1 - t0, 1), samples_50hz=len(grid), windows=len(W), status="ok")
        log.append(row)

        if (pid, act) == PLOT_RECORDING:
            ca = clean["acc"]
            plot_step("Step 5 - resampled to 50 Hz (acc x, 2 s zoom)", (ca.t.values, ca.x.values),
                      (grid, acc[:, 0]), "step5_resample.png", ("original ~100 Hz", "50 Hz"),
                      seconds=(grid[0] + 20, grid[0] + 22))
            plot_step("Step 7 - noise filter (acc x in g, 4 s zoom)", (grid, acc_g[:, 0]),
                      (grid, sig[:, 0]), "step7_filter.png", seconds=(grid[0] + 20, grid[0] + 24))

    # save individual + combined datasets
    for pid, parts in per_person.items():
        pd.concat(parts, ignore_index=True).round(DECIMALS).to_csv(
            os.path.join(OUT_DIR, "individual", f"{pid}_cleaned.csv"),
            index=False, float_format=f"%.{DECIMALS}f")
    combined = pd.concat([pd.concat(p) for p in per_person.values()], ignore_index=True).round(DECIMALS)
    combined.to_csv(os.path.join(OUT_DIR, "combined_group_cleaned.csv"),
                    index=False, float_format=f"%.{DECIMALS}f")
    np.savez_compressed(os.path.join(OUT_DIR, "group_windows.npz"),
                        X=np.concatenate(all_X), y=np.array(all_y), subject=np.array(all_s),
                        channels=np.array(CHANNELS))
    log = pd.DataFrame(log)
    log.to_csv(os.path.join(OUT_DIR, "cleaning_log.csv"), index=False)

    # summary figures
    ct = pd.crosstab(combined.subject, combined.activity)[ACTIVITIES]
    ax = ct.plot(kind="bar", figsize=(9, 4), width=0.8)
    ax.set_title("Step 8 - windows per participant and activity"); ax.set_ylabel("windows")
    plt.xticks(rotation=0); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "plots", "step8_class_balance.png"), dpi=130); plt.close()

    fig, ax = plt.subplots(figsize=(7, 4))
    for act in ACTIVITIES:
        d = combined[combined.activity == act]
        ax.scatter(d.mean_acc_x, d.std_acc_x, s=6, label=act, alpha=0.6)
    ax.set_xlabel("mean acc x (g)  - posture"); ax.set_ylabel("std acc x (g)  - movement")
    ax.set_title("Step 9 - posture (mean) vs movement (std) per window"); ax.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "plots", "step9_features.png"), dpi=130); plt.close()

    pd.set_option("display.width", 200)
    print(log[["participant", "activity", "acc_rate_hz", "acc_missing_removed", "acc_duplicates_removed",
               "acc_spikes_fixed", "gyro_spikes_fixed", "seconds_clean", "windows", "status"]].to_string(index=False))
    print("\nWindows per participant/activity:\n", ct.to_string())
    print(f"\nSaved to '{OUT_DIR}/'.")


if __name__ == "__main__":
    main()
