# Human Activity Recognition with Smartphone Sensors (Group 5)

Module: Securing the Internet of Things, Cyber Security Year 3, Semester 1 (Assessment S1: IoT Portfolio)

Can a model trained on a large public activity dataset still recognise activities in data we recorded ourselves, with different phones, different people and a different phone position? This repository holds our data, our code and our results.

**Short answer:** not on its own. Trained on the public waist-worn data, every model dropped to 42 to 61% accuracy on our trouser-pocket recordings. Once the models saw data recorded the way the phone is really worn, accuracy rose back to 98 to 99%.

---

## Repository structure

```
.
├── README.md
├── Public Dataset/              UCI HAR data, cleaned (features + raw windows)
├── Private Dataset/             our own Phyphox recordings: raw files, cleaned data, cleaning script
├── Simple ML Models.py          Random Forest, SVM, kNN, Decision Tree
├── Simple ML Model Results/     tables, confusion matrices, reports (output of the ML script)
├── Deep Learning Models.py      1D CNN and 2-layer LSTM (PyTorch)
└── Deep Learning Results/       tables, confusion matrices, curves, ML vs DL chart (output of the DL script)
```

---

## The data

| | Public: UCI HAR | Private: our recordings |
|---|---|---|
| Participants | 30 volunteers, aged 19 to 48 | 4 group members, coded P01 to P04 |
| Phone position | Waist | Front right trouser pocket, portrait |
| Devices | Samsung Galaxy S II | Samsung Galaxy A53 and A54 |
| Sampling | 50 Hz | 100 Hz, resampled to 50 Hz |
| Activities | 6 | the same 6 |
| Windows | 10,299 (7,352 train, 2,947 test) | 2,654 |

**Activities:** walking, walking_upstairs, walking_downstairs, sitting, standing, laying.

**Private data collection.** We recorded the accelerometer and gyroscope with the free phyphox app. Each person recorded each activity once: a 5 s start delay, then 150 s. That gives 24 recordings and 48 raw CSV files.

**Cleaning.** The raw recordings were cleaned to match UCI HAR: remove blank rows and duplicate timestamps, trim 3 s at each end, repair isolated spikes (Hampel filter), resample to 50 Hz, convert m/s² to g and rotate axes to match UCI, median plus 20 Hz low-pass filter, then cut 2.56 s windows (128 samples, 50% overlap). Each window gives 30 features (mean, std, min, max and mean FFT magnitude for 6 channels). The cleaning removed 421 duplicate timestamps and 3 spikes.

**Cleaned files used by the models** (the scripts find them by name, so they can sit anywhere inside the repository):

| File | Used by |
|---|---|
| `uci_train_cleaned.csv`, `uci_test_cleaned.csv` | ML models |
| `combined_group_cleaned.csv` | ML models |
| `uci_windows.npz` | Deep learning models |
| `group_windows.npz` | Deep learning models |

---

## Experiments

| | Train on | Test on | Question |
|---|---|---|---|
| **A** | UCI train | UCI test | Do the models work? |
| **B** | UCI train | Our data | Does it transfer to a pocket? |
| **C** | 3 of us | the 4th person | Does matching placement help? |
| **D** | UCI + 3 of us | the 4th person | Is combining best? |

In C and D every person is left out in turn, so every score is on someone the model has not seen.

**Models.** Classic ML on the 30 features: Random Forest, SVM (RBF), kNN (k = 5), Decision Tree (scikit-learn). Deep learning on the raw windows (128 × 6): 1D CNN and 2-layer LSTM (PyTorch), with early stopping and a fixed seed (42).

---

## Results (accuracy)

| Experiment | RF | SVM | kNN | Tree | CNN | LSTM |
|---|---|---|---|---|---|---|
| A: UCI → UCI | 83% | 86% | 82% | 78% | **93%** | 89% |
| B: UCI → our data | 54% | 49% | **61%** | 46% | 50% | 42% |
| C: 3 of us → the 4th | 93% | **98%** | **98%** | 86% | 96% | 90% |
| D: UCI + 3 of us → the 4th | 87% | 97% | 98% | 73% | **99%** | **99%** |

**What we found**
- The pipeline works: on UCI alone (A) the CNN reaches 93%.
- Experiment B is the big drop. The models learned a waist, not a pocket. For example, Random Forest labels sitting as laying, because a flat thigh puts gravity on a different axis.
- Matching data fixes it (C, 98%), and adding the large public set helps the deep models most (D, 99%).
- Where the sensor is worn matters more than which algorithm is used.

Full tables, per-person accuracy, classification reports and confusion matrices are in `Simple ML Model Results/` and `Deep Learning Results/`.

---

## How to run

Requirements: Python 3.9 or newer.

```bash
pip install numpy pandas scikit-learn matplotlib
pip install torch            # deep learning script only
```

Run the ML script first, then the deep learning script. You can press Run in your editor or use the terminal:

```bash
python "Simple ML Models.py"
python "Deep Learning Models.py"            # about 15 to 30 minutes on a laptop CPU
python "Deep Learning Models.py" --quick    # fewer epochs, for a fast check
```

- The scripts look for their input files by name, starting in their own folder and then the folders above it, so they work whatever the repository layout.
- Results are written to a folder next to the script. If Windows or OneDrive blocks creating it, the script prints a `NOTE:` and saves to `HAR_results` in your home folder instead.
- The deep learning script builds the ML vs DL comparison chart if it finds the ML results.
- Results use a fixed seed. Machine learning results should match across computers. Deep learning can differ very slightly between CPUs and PyTorch versions.

---

## Ethics and privacy

- All participants are group members who agreed to take part.
- Participants are identified only by codes (P01 to P04). No names appear in any data file.
- Only motion sensors were recorded: no location, audio or camera data.
- The data is used only for this assignment.

---

## Limitations

Four participants, two phone models, one recording per person and activity, and one training run per model with a fixed seed, so small differences between models are noise. The explanation that phone position causes the drop is supported by the confusion matrices and feature importances but not yet tested with a waist recording.
