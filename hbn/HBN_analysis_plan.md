# External replication on HBN-EEG: analysis plan (fixed before any EEG was downloaded)

Written 2026-12-15, before any HBN EEG file was downloaded or analysed. Only the public
`participants.tsv` tables (age, sex, CBCL factors, task availability) had been read, to count
eligible children. The SHA-256 of this file is recorded in `HBN_analysis_plan.sha256` at the
time of writing.

## Population
- HBN-EEG releases R1–R11 (`participants.tsv` of OpenNeuro ds005505–ds005516).
- Eligible: age 6.0–12.99 years, `RestingState` = available, CBCL `attention` factor not missing.

## Label
- CBCL bifactor **attention** factor (parent report), as released with HBN-EEG.
- High-attention-problem group = top tertile, comparison group = bottom tertile; cut points are
  computed on all eligible children before sampling. The middle tertile is excluded.
- This is a dimensional, parent-reported label, not a clinical ADHD diagnosis.

## Sample
- Because of storage limits, a random sample of 300 children from each group (seed 2026).
- If a recording cannot be read or has less than 20 s of artifact-free data, it is excluded and
  not replaced; exclusions are reported.

## EEG
- `RestingState` recording, whole file (eyes open and closed blocks together).
- 19 channels of the 10-20 system taken from the 129-channel GSN HydroCel net (nearest
  electrodes: Fp1 E22, Fp2 E9, F7 E33, F3 E24, Fz E11, F4 E124, F8 E122, T3 E45, C3 E36, Cz Cz,
  C4 E104, T4 E108, T5 E58, P3 E52, Pz E62, P4 E92, T6 E96, O1 E70, O2 E83).
- Resampled to 128 Hz to match the Nasrabadi data; then exactly the same pipeline as the main
  study (1–40 Hz band-pass, line-noise notch at **60 Hz** (US recordings), flat and outlier
  channel exclusion, average reference over good channels, 2-s windows, adaptive rejection of
  windows above 4 × the recording's median peak-to-peak amplitude).

## Analyses (same code and settings as the main study)
Primary:
1. **Leakage**: logistic regression and gradient boosting on relative band power of 2-s windows;
   child-level AUROC with windows assigned to folds at random versus grouped by child
   (5-fold, 5 seeds).
2. **Acquisition-only comparator**: recording duration and broadband amplitude (logistic
   regression) in 5 × 5 participant-disjoint cross-validation, against the two-concept head
   (fronto-central relative theta and beta, age-adjusted).

Secondary:
3. Extended-concept head (aperiodic, alpha and regional measures) and the end-to-end
   convolutional–transformer network (per-window unit SD, at most 40 windows per child,
   15 epochs), same splits.

## Expectations stated in advance
- H1: random window assignment raises child-level AUROC by at least 0.10 over child-grouped CV.
- H2: because the HBN resting protocol has a fixed length, recording duration and amplitude
  will not discriminate the groups (95% CI of AUROC includes 0.50). If they do, the acquisition
  shortcut is not specific to the Nasrabadi task.
- H3: the two-concept head will not exceed AUROC 0.60.
- H4: the end-to-end network will exceed the two-concept head.

Any deviation from this plan will be reported as such.
