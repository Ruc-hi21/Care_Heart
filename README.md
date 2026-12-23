# Care_Heart

Deep learning on two kinds of heart data, built for a bachelor's thesis:

1. **ECG:** classify single heartbeats as normal or abnormal, and measure how well that holds up on patients the model has never seen.
2. **MRI:** outline the left atrium in 3D scans with a U-Net, adapted from MONAI's spleen segmentation tutorial.

> **Research code, not a medical device.** Do not use it for diagnosis.

| Part | Status |
|---|---|
| ECG | Experiments finished, results below |
| MRI | Code written, final results pending |
| Thesis | Being written |

![30-second ECG strip with flagged beats](results/figures/strip_200.png)

*Record 200, a patient not used in training. Red tags are beats the model flags as abnormal; "expert: N" marks a false alarm. This is one of the better strips: [record 214](results/figures/strip_214.png) has 28 false alarms in 39 beats.*

## Main finding

**A good score on a random split does not carry over to new patients.** With the same beats and the same model, testing on unseen patients drops accuracy from 92.0 % to 69.2 %. Recall for supraventricular beats (S) falls from 87.1 % to 10.6 %.

![Recall and precision per class, same patients vs unseen patients](results/figures/patients_recall.png)

## ECG results

All values are percentages, averaged over 3 random seeds. Every model trains for a fixed 20 epochs, and the last epoch is used.

Beat classes: **N** normal, **S** supraventricular, **V** ventricular, **F** fusion, **Q** paced or unclassifiable.

### Unseen patients

Trained on 22 recordings and tested on 22 others (the split of de Chazal et al., 2004). "Same patients" uses the same beats, shuffled so that each patient can appear in both training and test data. "Rhythm" adds the time to the previous and next beat as input. Q is left out because only 15 such beats remain once paced recordings are excluded.

| Model | Test patients | Accuracy | S recall | V recall | False alarms on normal beats |
|---|---|---|---|---|---|
| 3-block CNN | same | 92.0 | 87.1 | 94.7 | 8.1 |
| 3-block CNN | unseen | 69.2 | 10.6 | 86.4 | 29.1 |
| 3-block CNN + rhythm | unseen | 76.3 | 15.0 | 87.3 | 21.3 |
| Residual CNN | unseen | 70.4 | 18.3 | 88.2 | 28.2 |
| Residual CNN + rhythm | unseen | 78.0 | 11.2 | 90.8 | 19.5 |

### Kaggle split

The ready-made split of the Kaggle file, with all five classes. It carries no patient IDs, so these scores say little about new patients.

| Model | Accuracy | Mean recall over classes | Abnormal beats caught | False alarms on normal beats |
|---|---|---|---|---|
| 3-block CNN, class weights | 92.6 ± 0.7 | 91.9 ± 0.2 | 97.3 ± 0.1 | 7.8 ± 0.8 |
| 3-block CNN, no weights | 97.8 ± 0.1 | 84.2 ± 0.9 | 91.6 ± 0.6 | 0.5 ± 0.0 |
| Residual CNN, class weights | 95.9 ± 0.2 | 93.5 ± 0.3 | 97.7 ± 0.2 | 4.0 ± 0.3 |

The model without class weights has the best accuracy, yet it misses about a third of the S and F beats.

### Limitations

- One recording (232) holds 1,381 of the 1,836 S beats in the unseen-patient test set, so S recall there mostly describes one patient.
- Recordings 201 (training) and 202 (test) come from the same person. The standard split is kept so results stay comparable; leaving out 202 changes accuracy by one point or less.

## MRI method

`mri/heart.py` keeps the tutorial's U-Net, loss, optimiser and patch size. It changes what the heart data requires:

- **Intensity:** each scan is scaled by its own percentiles, because the tutorial's range is a CT scale. `--ct-window` restores the original for comparison.
- **Padding:** training scans are padded to 96 slices, the depth of one training patch.
- **Validation:** 5-fold cross-validation, so each of the 20 labelled scans is tested once.

## Setup

Developed on Windows 11 with Python 3.13 and an 8 GB NVIDIA GPU. The ECG scripts also run on a CPU, but `mri/heart.py` needs CUDA.

The scripts look for data **next to** the repository, so clone it into a parent folder:

```bash
mkdir Hearty
cd Hearty
git clone https://github.com/Ruc-hi21/Care_Heart.git
python -m venv .venv
```

Activate the environment with `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Linux, macOS), then install:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install monai==1.6.2 wfdb==6.3.0 nibabel numpy pandas scipy scikit-learn matplotlib python-docx nbformat nbclient ipykernel
```

## Data

The datasets are not included. Download them and arrange them like this:

```text
Hearty/
├── Care_Heart/                    this repository
├── mitbih_train.csv
├── mitbih_test.csv
├── spleen_segmentation_3d.ipynb   only for the spleen run
└── data/
    ├── mitdb/                     100.dat, 100.hea, 100.atr, ...
    ├── heart/Task02_Heart/        imagesTr/, labelsTr/
    └── spleen/                    create it empty; the notebook downloads here
```

| Data | Source |
|---|---|
| `mitbih_*.csv` | [Kaggle: ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) |
| `mitdb/` | [PhysioNet: MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/1.0.0/) |
| `Task02_Heart/` | [Medical Segmentation Decathlon](http://medicaldecathlon.com/) |
| Spleen notebook | [MONAI tutorials](https://github.com/Project-MONAI/tutorials/blob/main/3d_segmentation/spleen_segmentation_3d.ipynb) |

## Running it

Run everything from the `Care_Heart` folder, in this order.

**ECG**

```bash
python ecg/extract_beats.py      # cut labelled beats out of the raw recordings
python ecg/plot_beats.py kaggle  # example beats from the Kaggle file
python ecg/plot_beats.py raw     # example beats in millivolts
python ecg/run_kaggle.py         # Kaggle split: 3 models x 3 seeds
python ecg/run_patients.py       # same vs unseen patients: 8 setups x 3 seeds
python ecg/figures.py            # result figures
python ecg/demo_strip.py         # ECG strips; add record numbers to pick some
```

Finished runs are saved in `../data/runs`, so interrupted training resumes there. Delete a run's file to train it again.

**MRI** (create the folder `results/mri` first)

```bash
python mri/run_spleen_notebook.py               # optional: the original tutorial
python mri/heart.py                             # 5 folds, 600 epochs each
python mri/heart.py --folds 0 --epochs 6        # short trial; overwrites fold 0
python mri/figures.py                           # result figures
python mri/overlay.py                           # model outline on the scans
```

## Repository layout

```text
ecg/        beat extraction, models, training and figures
mri/        left atrium segmentation and figures
results/    measured results (JSON) and figures (PNG)
thesis/     thesis text and the script that builds the Word file
logs.md     project log, including problems and mistakes
```

## References

- M. Kachuee, S. Fazeli, M. Sarrafzadeh. *ECG Heartbeat Classification: A Deep Transferable Representation.* 2018. [arXiv:1805.00794](https://arxiv.org/abs/1805.00794)
- P. de Chazal, M. O'Dwyer, R. B. Reilly. *Automatic Classification of Heartbeats Using ECG Morphology and Heartbeat Interval Features.* IEEE Transactions on Biomedical Engineering, 2004.
- G. B. Moody, R. G. Mark. *The Impact of the MIT-BIH Arrhythmia Database.* IEEE Engineering in Medicine and Biology Magazine, 2001.
- A. L. Simpson et al. *A Large Annotated Medical Image Dataset for the Development and Evaluation of Segmentation Algorithms.* 2019. [arXiv:1902.09063](https://arxiv.org/abs/1902.09063)
- M. J. Cardoso et al. *MONAI: An Open-Source Framework for Deep Learning in Healthcare.* 2022. [arXiv:2211.02701](https://arxiv.org/abs/2211.02701)

## License

The code is under the [MIT License](LICENSE). The datasets keep their own licences.
