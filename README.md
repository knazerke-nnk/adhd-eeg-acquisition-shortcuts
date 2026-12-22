# Recording duration rivals EEG features in ADHD classification

Code for the article *Recording duration rivals EEG features in ADHD classification: a participant-level validation with external replication*.

The code reproduces every table, figure and number in the manuscript from four public datasets:

- the Nasrabadi task-EEG dataset (121 children, IEEE DataPort),
- HYPERAKTIV (103 adults; CPT-II, actigraphy, heart rate; OSF),
- the Healthy Brain Network EEG release (HBN-EEG; 547 children with resting EEG), used as a pre-specified external replication,
- TDBRAIN (adults with a formal ADHD diagnosis and matched healthy adults; resting EEG), used as a second pre-specified replication with a clinical diagnosis.

The datasets are analysed separately; they are never merged, because they contain different people. No data are included in this repository (see *Data*).

## Installation

Python 3.10 or later.

```bash
pip install -r requirements.txt
```

`requirements-lock.txt` lists the exact versions used for the manuscript.

## Reproducing the results

```bash
# Main analyses: Tables 2-3, S2-S3 (about 25 min on 2 CPU cores without networks)
python run_study.py --eeg data/eeg --hyperaktiv data/hyperaktiv --out results --skip-neural
# quick check (about 2 min)
python run_study.py --eeg data/eeg --hyperaktiv data/hyperaktiv --out results --quick

# HBN external replication: select, download and convert the recordings
python hbn_prepare.py select   --participants hbn/participants --out hbn/hbn_sample.csv
python hbn_prepare.py download --sample hbn/hbn_sample.csv --raw hbn_raw        # about 60 GB
python hbn_prepare.py convert  --sample hbn/hbn_sample.csv --raw hbn_raw --out hbn_19ch   # 19 channels, 128 Hz

# All analyses added in revision: networks, statistics, ICA, cluster tests, HBN
python run_revision2.py --eeg data/eeg --hyperaktiv data/hyperaktiv --hbn-npz hbn_19ch \
       --hbn-sample hbn/hbn_sample.csv --main-cache results/cache --out results
```

In the manuscript the HBN networks were first run in one cross-validation repeat and completed to five repeats on the same splits with:

```bash
python hbn_net_repeats.py --arch convtf  --npz hbn_19ch --table results/cache/hbn_table.pkl --out results/cache/res_hbn_net_r1to4_convtf.pkl
python hbn_net_repeats.py --arch shallow --npz hbn_19ch --table results/cache/hbn_table.pkl --out results/cache/res_hbn_net_r1to4_shallow.pkl
```

`run_revision2.py` now runs all five repeats directly.

Scripts set one thread per process (`OMP_NUM_THREADS=1`); gradient boosting slows down more than tenfold when processes share cores. On CPU, one repeat of five-fold cross-validation takes about 30 min for all networks on the Nasrabadi data, and about 10 min (convolutional-transformer) and 22 min (ShallowConvNet) on HBN. Splits depend only on the seed, the labels and participant IDs, so all models see the same folds and reruns give identical predictions.

## Pre-registered HBN analysis

`hbn/HBN_analysis_plan.md` is the analysis plan for the external replication, written before any HBN recording was downloaded. Its SHA-256 hash, recorded at that time, is in `hbn/HBN_analysis_plan.sha256`:

```bash
sha256sum hbn/HBN_analysis_plan.md
# bc9dc0d43cdacfd4903295b98d42ddfd742b1f00c278a137bbf5d58d5d4ebf8a
```

`hbn/hbn_sample.csv` lists the 600 sampled HBN participants; `hbn/hbn_prespecified_hypotheses.csv` gives the outcome of each pre-specified hypothesis.

## Pre-registered TDBRAIN analysis (second replication, clinical diagnosis)

`tdbrain/TDBRAIN_analysis_plan.md` was written from the TDBRAIN data descriptor before any TDBRAIN file was read; its SHA-256 hash is in `tdbrain/TDBRAIN_analysis_plan.sha256`, and the plan was committed (commit 20cece8) after the participant table had been read for matching and before any EEG file was downloaded.

```bash
sha256sum tdbrain/TDBRAIN_analysis_plan.md
# 74542faf9371bdbc5dfbc5169f0cd4fe787f9dc8ec87dc223988d7b02c03d266

# matching from the participant table only (primary: plan; reverse: declared deviation)
python run_tdbrain.py select  --participants participants_V3.1.xlsx --out tdbrain_samples
# eyes-closed and eyes-open recordings: 19 channels, 128 Hz
python run_tdbrain.py convert --bids TDBRAIN_Dataset_V3_1 --ids tdbrain_samples/tdbrain_participant_ids.csv --task restEC --out td_EC
python run_tdbrain.py convert --bids TDBRAIN_Dataset_V3_1 --ids tdbrain_samples/tdbrain_participant_ids.csv --task restEO --out td_EO
# leakage, acquisition and provenance comparators, all non-neural models (5 x 5-fold CV)
python run_tdbrain.py analyse --npz td_EC --sample tdbrain_samples/tdbrain_matched_sample.csv --name primary_EC --out results/tdbrain
python run_tdbrain.py analyse --npz td_EC --sample tdbrain_samples/tdbrain_matched_sample.csv --name primary_EC_datasetNA --stratum dataset_not_recorded --out results/tdbrain
python run_tdbrain.py analyse --npz td_EC --sample tdbrain_samples/tdbrain_reverse_matched_sample.csv --name reverse_EC --out results/tdbrain
python run_tdbrain.py analyse --npz td_EO --sample tdbrain_samples/tdbrain_matched_sample.csv --name primary_EO --out results/tdbrain
python run_tdbrain.py analyse --npz td_EO --sample tdbrain_samples/tdbrain_reverse_matched_sample.csv --name reverse_EO --out results/tdbrain
# end-to-end networks, eyes closed
for a in convtf shallow; do
  python run_tdbrain.py networks --npz td_EC --sample tdbrain_samples/tdbrain_matched_sample.csv --name primary_EC --arch $a --out results/tdbrain
  python run_tdbrain.py networks --npz td_EC --sample tdbrain_samples/tdbrain_reverse_matched_sample.csv --name reverse_EC --arch $a --out results/tdbrain
done
```

TDBRAIN may not be redistributed. `tdbrain/tdbrain_participant_ids.csv` lists only the participant identifiers of both samples; labels, ages and recording-context fields must be taken from the participant table that Brainclinics provides. `tdbrain/tdbrain_prespecified_hypotheses.csv` gives the outcome of H1-H5, and `tdbrain/tables/` the performance tables.

## Data

| Dataset | Source | Layout expected by the code |
|---|---|---|
| Nasrabadi et al., *EEG data for ADHD / Control children* | IEEE DataPort, https://doi.org/10.21227/rzfh-zn36 (CC BY 4.0) | `data/eeg/ADHD_part1`, `ADHD_part2`, `Control_part1`, `Control_part2` with `.mat` files |
| HYPERAKTIV (Hicks et al., 2021) | OSF, https://doi.org/10.17605/OSF.IO/3AGWR | `data/hyperaktiv/` with `patient_info.csv`, `CPT_II_ConnersContinuousPerformanceTest.csv`, `activity_data/`, `hrv_data/` |
| HBN-EEG (Shirazi et al., 2024), RestingState | S3 bucket `fcp-indi` (releases R1-R9) and `openneuro.org` (R10-R11); participant tables ds005505-ds005516 | `hbn/participants/ds0055xx.tsv`, then `hbn_prepare.py` |
| TDBRAIN V3.1 (van Dijk et al., 2022), restEC and restEO | Brainclinics Foundation, https://brainclinics.com/resources, after registration and acceptance of the data-use terms (no redistribution) | `participants_V3.1.xlsx` and the BIDS folder `TDBRAIN_Dataset_V3_1/sub-*/ses-1/eeg/*.bdf`, then `run_tdbrain.py` |

## Modules

| File | Purpose | Manuscript section |
|---|---|---|
| `adhd_concepts/eeg_features.py` | 10-20 channel order and its check, window cache, adaptive rejection, relative band power, recording duration and amplitude, extended concepts (specparam, alpha peak, regional power), stress modifications | 3.1, 4.1, 4.6, 4.7 |
| `adhd_concepts/hyp_features.py` | CPT-II trial decoding, actigraphy, RR intervals, quality as data fraction, bootstrap reliability, stream truncation | 3.1, 3.5, 4.2 |
| `adhd_concepts/head.py` | centred splines, quality-weighted design, age adjustment, affine calibration | 3.2-3.4 |
| `adhd_concepts/models2.py` | screening head and all comparators: errors-in-variables head, pyGAM, EBM, NAM | 3.3-3.6, 4.5-4.6 |
| `adhd_concepts/engine.py` | participant-disjoint 5 x 5 cross-validation, calibration subset, Se >= 0.90 threshold, split conformal sets, stress tests, decision curves | 3.7, 4.5 |
| `adhd_concepts/evaluate.py` | metrics, participant bootstrap, conformal and robustness summaries | 4.5 |
| `adhd_concepts/study_eeg.py`, `study_hyp.py` | analyses of Tables 2-3 and S2-S3, robustness, decomposition audit, window leakage, effect curves | 4-5 |
| `adhd_concepts/neural2.py`, `study_e2e.py` | convolutional-transformer, EEGNet-8,2, ShallowConvNet, stacking, occlusion, first-N-seconds variant | 3.6, 4.6, 5.3 |
| `adhd_concepts/study_hbn.py` | HBN loading and external replication models | 4.3, 5.4 |
| `run_tdbrain.py` | TDBRAIN matching, conversion to 19 channels at 128 Hz, models with the acquisition and provenance comparators, networks | 4.4, 5.5 |
| `adhd_concepts/eeg_extra.py` | ICA with ICLabel, cluster permutation tests (MNE) | 4.1, 4.8, 5.1 |
| `adhd_concepts/stats2.py` | Nadeau-Bengio corrected t-test, Holm correction, Riley sample size | 4.5, 5.8 |
| `adhd_concepts/head_props.py` | explicit Lipschitz constants, profile loss over gamma | 3.4, 5.6-5.7 |
| `adhd_concepts/manuscript_values.py` | numbers of the original manuscript, used only for the reconciliation table | - |

`data.py`, `concepts.py`, `models.py` and `run_experiments.py` are a generic pipeline for other multimodal data and are not used in the article.

## Notes

- AUPRC is computed as average precision, with tied predictions treated as one threshold.
- The channel order given on the Nasrabadi dataset page does not match the data; the standard 10-20 order is used and checked (`eeg_channel_order_check.json`).
- This is internal validation on single-centre case-control samples plus two external replications, one against parent-rated attention problems (HBN) and one against a clinical diagnosis in adults (TDBRAIN); predictive values do not transfer to screening populations, and no model here is a clinical tool.

## Citation

If you use this code, please cite the article (see `CITATION.cff`).

## License

Code: MIT License (see `LICENSE`). The datasets keep their own licences.
