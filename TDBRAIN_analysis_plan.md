# Second external replication on TDBRAIN: analysis plan (fixed before any TDBRAIN file was downloaded)

Written 2026-12-21, before any TDBRAIN file (participant table or EEG) was downloaded or read.
Only the public data descriptor (van Dijk et al., 2022, Scientific Data 9, 333) and the
Brainclinics web pages had been read. The SHA-256 of this file is recorded in
`TDBRAIN_analysis_plan.sha256` at the time of writing.

Purpose: to repeat the HBN replication against a **clinical** ADHD diagnosis instead of a
parent rating, with the same code and settings as the main study.

## Population
- TDBRAIN (Brainclinics Foundation), participant table and resting-state EEG.
- Only participants whose clinical labels are released (not marked `REPLICATION`); first EEG
  session of each participant only.
- Eligible: age >= 6.0 years; eyes-closed resting recording available.

## Label
- ADHD group: indication ADHD **with a formal diagnosis recorded** in the participant table
  (the descriptor's "formal diagnosis (Dx)"). Participants with ADHD as indication but no formal
  diagnosis are excluded from the primary analysis.
- Comparison group: participants recorded as healthy.
- Other indications (MDD, OCD, other) are excluded.
- If the table separates a confirmed diagnosis from a provisional one, only confirmed diagnoses
  count as ADHD.

## Matching
- Because healthy participants are expected to be fewer and older than ADHD participants, each
  healthy participant is matched to up to three ADHD participants on sex and age (caliper
  2 years below age 18, 5 years from age 18), greedy nearest-neighbour matching in random order
  (seed 2026). Unmatched participants are excluded. Matching uses only age and sex; it is done
  before any EEG is read.
- Secondary: the same analysis restricted to ages 6-17, run only if at least 20 healthy
  participants are in that range after matching.

## EEG
- Primary: eyes-closed resting recording (2 min). Secondary: eyes-open recording (2 min).
- 19 channels of the 10-20 system taken from the 26-channel 10-10 montage (Fp1, Fp2, F7, F3,
  Fz, F4, F8, T7, C3, Cz, C4, T8, P7, P3, Pz, P4, P8, O1, O2; T7/T8/P7/P8 in the positions of
  T3/T4/T5/T6).
- Resampled to 128 Hz to match the Nasrabadi data; then exactly the same pipeline as the main
  study and HBN (1-40 Hz band-pass, line-noise notch at **50 Hz** (Dutch recordings), flat and
  outlier channel exclusion, average reference over good channels, 2-s windows, adaptive
  rejection of windows above 4 x the recording's median peak-to-peak amplitude).
- A recording that cannot be read or has less than 20 s of artifact-free data is excluded and
  not replaced; exclusions are reported.

## Analyses (same code and settings as the main study and HBN)
Primary:
1. **Leakage**: logistic regression and gradient boosting on relative band power of 2-s windows;
   participant-level AUROC with windows assigned to folds at random versus grouped by participant
   (5-fold, 5 seeds).
2. **Acquisition-only comparator**: recording duration and broadband amplitude (logistic
   regression), 5 x 5 participant-disjoint cross-validation, against the two-concept head
   (fronto-central relative theta and beta, age-adjusted).
3. **Provenance comparator**: the year of the EEG session (and, if released, any recording-batch
   or cohort field), logistic regression, same splits. A known risk in TDBRAIN is that healthy
   participants were recorded in different periods or projects than patients.

Secondary:
4. Extended-concept head, theta/beta ratio, gradient boosting and MLP on the full feature set,
   window-level GBM, and the end-to-end networks (convolutional-transformer and ShallowConvNet,
   per-window unit SD, at most 60 windows per participant, same settings as HBN), all 5 x 5,
   same splits.
5. If the provenance comparator discriminates (H5), every primary model is re-run within the
   session years in which both groups were recorded.
6. If medication status on the day of recording is released, all primary models are re-run
   excluding participants who took ADHD medication that day.

## Expectations stated in advance
- H1: random window assignment raises participant-level AUROC by at least 0.10 over grouped CV.
- H2: because the TDBRAIN resting protocol has a fixed length, recording duration and amplitude
  will not discriminate the groups (95% CI of AUROC includes 0.50).
- H3: the age-adjusted two-concept head will not exceed AUROC 0.60.
- H4: the end-to-end network will exceed the two-concept head.
- H5: the provenance comparator will discriminate the groups (95% CI of AUROC excludes 0.50);
  if it does, results of models that can learn recording conditions are read with this caveat.

Results are reported for every hypothesis whether it is supported or not. Any deviation from
this plan will be reported as such.
