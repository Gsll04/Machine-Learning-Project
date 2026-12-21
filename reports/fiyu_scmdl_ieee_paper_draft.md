# Fiyu! Whistle-Controlled Computer Using Split-Combine-Merge Deep Learning: Reproducibility Audit, Feature Selection, and Live Demo

**Authors:** Ece Naz Ünsal (Anonymized ID), Co-Author (Anonymized), Didem Abidin, Muhammet Gökhan Erdem

## Abstract
We present a leakage-aware, reproducible evaluation of *Fiyu!*, a 10-class whistle-controlled computer interface (`C01`--`C10`) building upon Abidin and Erdem (IEEE Access, 2025, DOI: 10.1109/ACCESS.2025.3562551). After excluding 10 corrupted `ftypM4A` recordings from participant `P01`, 1,459 valid recordings and 50 cleaned numerical features (0 NaN/inf) were analyzed under participant-grouped `GroupKFold` cross-validation. We report macro-averaged F1, precision, and recall, compare full vs. selected features (`k=20`) using Chi-square and a shadow-feature approximation (noting it is not official `BorutaPy`), document the SCM-DL architecture, and provide a keyboard-gated `sounddevice` live demo operating in `dry-run` mode by default with a 1.2 s cooldown.

**Index Terms--** whistle recognition, human-computer interaction, Split-Combine-Merge, GroupKFold, macro F1, feature selection.

## I. Introduction
Whistle-based interfaces offer hands-free computer control, yet evaluation pipelines often suffer from speaker leakage, missing architecture specifications, and uncalibrated live triggers. In this work, we audit and extend the *Fiyu!* pipeline across preprocessing, leakage-free validation, feature selection, SCM-DL training, and real-time safety.

## II. Related Work
Prior whistle-controlled interaction studies examine pitch contours and spectral envelopes; we cite Abidin and Erdem (2025) as the reference baseline and explicitly separate our leakage-controlled re-evaluation from earlier single-split drafts.

## III. Dataset Audit and Anonymization
- **Valid recordings:** 1,459 (10 corrupted `ftypM4A` files from `P01` removed).
- **Classes:** `C01`--`C10`.
- **Feature engineering:** Silence trimming (`top_db=25`), active RMS-masked `f0` (`yin`, 300--4000 Hz), onset/tempo rhythm descriptors, spectral statistics, and MFCC mean/std (50 numeric features, 0 NaN/inf after excluding the empty `error` log column).
- **Privacy & anonymization:** Raw student/participant identifiers are replaced with `P01` or redacted in public artifacts.

## IV. Leakage-Free Validation and Feature Selection
All scaling (`StandardScaler` / `MinMaxScaler`) and selection steps are fit inside 5-fold participant-grouped `GroupKFold` splits. All classification metrics use **macro averaging** across the 10 classes.
- **ExtraTrees baseline (5-seed `GroupKFold` macro F1):** Full features: `0.3587`; Chi-square (`k=20`): `0.3107`; Shadow-feature Boruta approximation (`k=20`): `0.3958`. *Methodological note:* Shadow-feature selection approximates Boruta-style comparisons and does not replace official `BorutaPy`.

## V. SCM-DL Architecture and Training
`SCMDL` uses three parallel linear branches (`64`, `64`, `128` units with `ReLU` and `Dropout(0.3)`), concatenates them (`256` dims), and passes through a classification head (`256 -> 128 -> 64 -> 10`). Training uses `AdamW` (`lr=1e-3`, `weight_decay=1e-4`), `batch_size=64`, and `CrossEntropyLoss`.
- **3-seed `GroupKFold` (`42`, `101`, `202`, 25 epochs):** Full features mean macro F1 `0.4130`; selected `k=20` mean macro F1 `0.3953`.
- **Seed 42 OOF summary (`k=20`):** macro precision `0.4056`, macro recall `0.4198`, macro F1 `0.4064`.
- *Statistical caveat:* Runtime constraints limited this checkpoint run to 3 seeds rather than 5+ seeds; per-seed standard deviations and unseen-user splits should be reported alongside confidence intervals without overclaiming superiority.

## VI. Live Microphone Demo and Safety
`src/realtime_demo_mic.py` uses `sounddevice` (16 kHz mono), replaces `C10`-based activation with an explicit keyboard gate (`Enter` to record, `q` to quit), enforces a single `1.2 s` cooldown, and defaults to `dry-run` (`--execute` required for command dispatch). During initial testing, repeated `C06` predictions (`0.459`--`0.929`) highlighted class/environment bias that must be disclosed during evaluation.

## VII. Limitations, Error Analysis, and Future Work
Remaining items before final submission: (1) burst-level duration and inter-burst silence features to separate rhythmic classes (`C03`, `C08`, `C09`, `C10`) and `C01`/`C02` pitch contours; (2) calibrated `s`/`Hz` spectrograms and per-class FFT plots; (3) speaker-, loudness-, and noise-stratified error analysis; and (4) full 6--8 page IEEE typesetting and recorded team video.

## References
1. D. Abidin and M. G. Erdem, "Whistle-controlled computer interface using deep learning," *IEEE Access*, 2025, doi: 10.1109/ACCESS.2025.3562551.
