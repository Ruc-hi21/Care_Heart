# Project log

Everything done to make this project work, in order, including what went wrong.

## 23 December 2026

**Starting point.** Folder had the Kaggle ECG CSVs (MIT-BIH and PTB), two papers (Kachuee 2018, Simpson 2019), MONAI's spleen notebook and this empty repository.
Laptop: i7-13620H, 24 GB RAM, RTX 5050 Laptop GPU with 8 GB, Windows 11.

**Decisions made by the project owner.** Bachelor's thesis, in Word. Test on unseen patients as well as on the Kaggle split. Run the spleen notebook first.

**Data checks.** Train 87,554 beats, test 21,892, total 109,446, all rows 188 columns.
Test class counts: N 18,118, S 556, V 1,448, F 162, Q 1,608.

**Problem: PhysioNet download failed.** All 144 files were empty: physionet.org now redirects to its Amazon mirror and `curl` was not following redirects. Fixed by downloading from the mirror (`physionet-open.s3.amazonaws.com`).

**Finding: Kaggle beats are scaled one by one.** 99.9 % have minimum 0 and maximum 1, and each starts at the R peak.
So the "V beats are taller" difference is erased in this file, and only half of the QRS width is visible. Added a second plot from the raw recordings in millivolts.

**Finding: the spleen notebook cannot be reused unchanged on MRI.** It clips intensities to -57..164 Hounsfield units, which is a CT scale. Replaced by per-scan percentiles; the original version is kept as an experiment.

**Environment.** Python 3.13, PyTorch 2.11 (CUDA 12.8), MONAI 1.6.2, wfdb 6.3 in `Hearty/.venv`.

**Data verified.** All 144 raw ECG files match PhysioNet's SHA-256 list. Heart and spleen archives match MONAI's published MD5 sums.

**V beats measured on the raw recordings** (90,068 N, 7,008 V; median). Width at half height: 24 ms (N) vs 64 ms (V). Height: 1.54 mV vs 1.72 mV. So V beats are clearly wider but only slightly taller.

**Problem: training was very slow.** 11-21 s per epoch for a 58,000-parameter network. Causes: overhead of launching many tiny GPU steps on Windows, the laptop running on battery, and memory almost full (0.6 GB free) when four runs were started together. That attempt was stopped.
Fixes: fused Adam, two runs side by side instead of four, charger connected, and each finished run saved so training can resume.

**Mistake: a diagnostic command printed its own output file in a loop.** Stopped; no project files affected.

**Problem: the notebook's settings crash on the heart data.** At 1.5 x 1.5 x 2 mm spacing a heart scan is about 89 slices deep, but training patches are 96 deep. Fixed by zero-padding the training scans to 96. Found in a six-epoch trial.

## 24 December 2026

**ECG, Kaggle split** (3 seeds, 20 epochs, last epoch used, mean ± SD in %).

| Model | Accuracy | Mean recall over classes | Abnormal beats caught | False alarms on normal beats |
|---|---|---|---|---|
| 3-block CNN, class weights | 92.6 ± 0.7 | 91.9 ± 0.2 | 97.3 ± 0.1 | 7.8 ± 0.8 |
| 3-block CNN, no weights | 97.8 ± 0.1 | 84.2 ± 0.9 | 91.6 ± 0.6 | 0.5 ± 0.0 |
| Residual CNN, class weights | 95.9 ± 0.2 | 93.5 ± 0.3 | 97.7 ± 0.2 | 4.0 ± 0.3 |

The unweighted model has the best accuracy but misses a third of S and F beats. No test beat is an exact copy of a training beat.

**ECG, unseen patients** (same beats and model code; only the split changes; 3 seeds).

| Model | Split | Accuracy | S recall | V recall | False alarms |
|---|---|---|---|---|---|
| 3-block CNN | same patients | 92.0 | 87.1 | 94.7 | 8.1 |
| 3-block CNN | unseen patients | 69.2 | 10.6 | 86.4 | 29.1 |
| 3-block CNN + rhythm | unseen patients | 76.3 | 15.0 | 87.3 | 21.3 |
| Residual CNN | unseen patients | 70.4 | 18.3 | 88.2 | 28.2 |
| Residual CNN + rhythm | unseen patients | 78.0 | 11.2 | 90.8 | 19.5 |

Record 232 holds 1,381 of the 1,836 S test beats, so S recall is mostly a score for one patient. No setting was changed after seeing these results.

**Mistake: a wfdb function was renamed following a deprecation warning,** but the new one takes different arguments and broke the demo. Reverted; re-extracted beats are identical to those used for training.

**Monitor strips made** for all 10 unseen-patient records with three or more V beats in a 30 s window. Record 200 is a good case, record 214 a bad one.

**Checked: the standard patient split is not perfectly clean.** PhysioNet states that records 201 (training) and 202 (test) are the same man. Kept for comparability; results without 202 are also reported and differ by one point or less in accuracy.
