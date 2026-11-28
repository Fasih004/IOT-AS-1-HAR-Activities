# IOT-AS-1-HAR-Activities
Human Activity Recognition using smartphone accelerometer and gyroscope data, comparing ML and deep learning models on the UCI HAR dataset and our own Phyphox recordings.

Module: Securing the Internet of Things, Cyber Security Year 3, Semester 1

---

## Project overview

1. **Public dataset:** UCI HAR (30 participants, waist-mounted phone, 50 Hz).
2. **Private dataset:** recorded by our group of 4 with the Phyphox app.
3. **Cleaning:** a reproducible Python pipeline converts the raw Phyphox exports into the same format as UCI HAR.
4. **Modelling:** a simple ML model (Random Forest / kNN) is trained on UCI HAR and tested on both datasets, then compared with a deep learning model (CNN / LSTM).

### Activities

| Label | Description |
|---|---|
| `walking` | Normal pace on flat ground |
| `walking_upstairs` | Climbing stairs |
| `walking_downstairs` | Descending stairs |
| `sitting` | Sitting still on a chair |
| `standing` | Standing still |
| `laying` | Lying flat on the back |

---

## Repository structure

```
IOT-AS-1-HAR-Activities/
├── README.md
├── Private Dataset/
│   ├── All Raw Files/              48 raw Phyphox CSVs (accelerometer + gyroscope)
│   ├── clean_group_data.py         cleaning pipeline
│   └── cleaned/                    pipeline output (see "Outputs")
```

---

## Data collection (private dataset)

| Item | Detail |
|---|---|
| Participants | 4 group members, coded P01 to P04 |
| App | Phyphox 1.2.1, custom "simple experiment" (accelerometer + gyroscope) |
| Sampling rate | 100 Hz |
| Recording | Timed run: 5 s start delay, 150 s duration per activity |
| Phone placement | Front right trouser pocket, portrait orientation, same for all participants |
| Devices | Samsung Galaxy A53 (SM-A536E) and Samsung Galaxy A54 (SM-A546E), both Android 16 |
| Sensor (both phones) | STMicroelectronics LSM6DSO. Accelerometer: ±78.5 m/s², resolution 0.0024 m/s². Gyroscope: ±17.5 rad/s, resolution 0.00061 rad/s |
| Phone per participant | A53: P01, P02. A54: P03, P04 |
| Total | 4 participants × 6 activities × 2 sensors = 48 raw files |

Raw files are named `<participant>_<activity>_<sensor>.csv`, e.g. `P01_walking_Accelerometer.csv`.

---

## Cleaning pipeline

`clean_group_data.py` turns the raw Phyphox exports into cleaned datasets aligned with UCI HAR.

| Step | What it does | Why |
|---|---|---|
| 1. Load & standardise | Reads every CSV, renames Phyphox columns, gets participant and activity from the file name | Consistent structure |
| 2. Missing values & duplicates | Drops blank cells and repeated timestamps, sorts by time | Removes logging artefacts |
| 3. Trim edges | Removes the first and last 3 s of each recording | Phone settling in / being taken out of the pocket |
| 4. Spike removal | Hampel filter; only isolated one-sample glitches are interpolated, real foot impacts are kept | Removes sensor glitches without deleting real movement |
| 5. Resample to 50 Hz | Puts accelerometer and gyroscope on one shared clock | Matches the UCI HAR sampling rate |
| 6. Unit conversion | Acceleration m/s² → g | Matches UCI HAR units |
| 6b. Axis alignment | Rotates axes 90° about z (x ← y, y ← −x) | Portrait phone: puts gravity on x as in UCI HAR |
| 7. Noise filter | Median filter + 3rd-order 20 Hz Butterworth low-pass | Same filtering as UCI HAR |
| 8. Windowing | 2.56 s windows (128 samples), 50% overlap | Same segmentation as UCI HAR |
| 9. Feature extraction | Mean, std, min, max and mean FFT magnitude for each of the 6 channels (30 features) | Input for the ML models |

### Cleaning results

| Check | Result |
|---|---|
| Missing values | 0 |
| Duplicate timestamps removed | 421 (226 accelerometer, 195 gyroscope) |
| Spikes fixed | 3 (accelerometer only) |
| Rows trimmed per file | About 600 (3 s at each end) |
| Clean duration per recording | 134 to 144 s |
| Final windows | **2,654** (about 111 per participant per activity) |

The cleaning shows the two phones' small calibration difference (gravity read as 9.72 vs 9.83 m/s²). The filtering and feature extraction absorb it.

---

## Outputs

Running the script creates `Private Dataset/cleaned/`:

| File | Contents | Used for |
|---|---|---|
| `individual/P01_cleaned.csv` … `P04_cleaned.csv` | 30 features per window, one file per participant | Per-participant analysis |
| `combined_group_cleaned.csv` | All participants combined (2,654 windows) | Random Forest / kNN |
| `group_windows.npz` | Cleaned raw windows, shape (N, 128, 6) | CNN / LSTM |
| `cleaning_log.csv` | What each step changed in each recording | Documentation |
| `plots/` | Figures for the steps: trim, spikes, resampling, filter, class balance, features | Report and slides |

---

## Public dataset

**UCI Human Activity Recognition Using Smartphones**: 30 volunteers aged 19 to 48, Samsung Galaxy S II worn on the waist, accelerometer and gyroscope at 50 Hz, the same 6 activities, 10,299 windows.

The dataset is not included in this repository. Downloaded from the UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/240/humanactivityrecognitionusingsmartphones

> Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013). *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C54S4K. Licensed under CC BY 4.0.

### Differences between the datasets

| | UCI HAR | Our dataset |
|---|---|---|
| Phone position | Waist | Front trouser pocket (thigh) |
| Orientation | Gravity on x | Portrait; rotated to x during cleaning |
| Sampling | 50 Hz | 100 Hz, resampled to 50 Hz |
| Devices | Samsung Galaxy S II | Samsung Galaxy A53 and A54 |
| Labelling | From video | One activity per recording |
| Participants | 30 | 4 |

These differences are expected to lower accuracy when a model trained on UCI HAR is tested on our data. Measuring that drop is part of the evaluation.

---

## Ethics and privacy

- All participants are group members who agreed to take part.
- Participants are identified only by codes (P01 to P04). No names appear in any data file.
- Only motion sensors were recorded. No location, audio or camera data was collected.

---
