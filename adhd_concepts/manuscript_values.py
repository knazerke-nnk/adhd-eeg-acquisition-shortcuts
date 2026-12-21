"""Numbers reported in the submitted manuscript (Tables 2 and 3 and Section 5 text), used only
to check the reproduction. Columns: AUROC, CI low, CI high, AUPRC, Brier, calibration slope,
sensitivity, specificity."""

COLS = ["auroc", "auroc_lo", "auroc_hi", "auprc", "brier", "cal_slope", "sensitivity", "specificity"]

TABLE2 = {
    "Recording duration and amplitude only": (0.694, 0.603, 0.774, 0.719, 0.224, 0.67, 0.84, 0.37),
    "Theta/beta ratio only (exploratory)": (0.641, 0.549, 0.726, 0.615, 0.241, 0.53, 0.81, 0.42),
    "Unrestricted feature fusion (GBM)": (0.622, 0.551, 0.687, 0.645, 0.240, 0.69, 0.84, 0.29),
    "Gradient boosting, same concepts": (0.561, 0.495, 0.621, 0.562, 0.252, 0.52, 0.83, 0.29),
    "Unrestricted feature fusion (MLP)": (0.559, 0.497, 0.620, 0.573, 0.250, 0.50, 0.83, 0.24),
    "Proposed head (fixed quality weighting, γ = 1)": (0.532, 0.472, 0.594, 0.529, 0.257, 0.19, 0.82, 0.25),
    "Proposed head, learned quality weighting": (0.493, 0.449, 0.539, 0.504, 0.263, -0.01, 0.79, 0.22),
    "Augmented training, no quality weighting": (0.489, 0.445, 0.535, 0.498, 0.262, 0.03, 0.82, 0.20),
    "Missingness/quality only": (0.497, 0.466, 0.530, 0.503, 0.250, -0.30, 1.00, 0.00),
}

TABLE3 = {
    "Augmented training, no quality weighting": (0.786, 0.701, 0.861, 0.807, 0.191, 0.74, 0.84, 0.51),
    "Proposed head, learned quality weighting": (0.776, 0.695, 0.852, 0.797, 0.198, 0.71, 0.84, 0.49),
    "Proposed head (fixed quality weighting, γ = 1)": (0.762, 0.672, 0.842, 0.782, 0.201, 0.74, 0.81, 0.47),
    "Proposed head without quality weighting": (0.766, 0.674, 0.845, 0.776, 0.201, 0.74, 0.80, 0.50),
    "Behavioral concepts only": (0.767, 0.673, 0.851, 0.793, 0.202, 0.62, 0.84, 0.47),
    "Behavioral-only logistic regression": (0.753, 0.664, 0.842, 0.786, 0.207, 0.66, 0.87, 0.35),
    "Gradient boosting, same concepts": (0.742, 0.665, 0.813, 0.769, 0.211, 0.67, 0.82, 0.47),
    "Unrestricted feature fusion (GBM)": (0.725, 0.642, 0.795, 0.771, 0.214, 0.77, 0.84, 0.38),
    "Unrestricted feature fusion (MLP)": (0.659, 0.584, 0.734, 0.679, 0.233, 0.77, 0.82, 0.36),
    "Without behavioral concepts": (0.493, 0.445, 0.540, 0.539, 0.257, 0.07, 0.81, 0.17),
    "Sensor concepts only": (0.487, 0.436, 0.532, 0.537, 0.260, -0.02, 0.79, 0.15),
    "Physiology concepts only": (0.533, 0.482, 0.588, 0.559, 0.256, 0.52, 0.81, 0.32),
    "Missingness/quality only": (0.511, 0.458, 0.569, 0.535, 0.264, 0.04, 0.85, 0.21),
}

# Selected text values (Section 5)
TEXT = {
    "leak_gbm_window_random": 0.882, "leak_gbm_window_grouped": 0.652,
    "leak_lr_window_random": 0.774, "leak_lr_window_grouped": 0.638,
    "leak_gbm_child_random": 0.985, "leak_gbm_child_grouped": 0.763,
    "leak_lr_child_random": 0.887, "leak_lr_child_grouped": 0.722,
    "hyp_all103_head": 0.762, "hyp_all103_beh_lr": 0.756, "hyp_all103_mlp": 0.637,
    "hyp_stress_cpt30_fixed": 0.637, "hyp_stress_cpt30_noweight": 0.739, "hyp_stress_cpt30_learned": 0.716,
    "hyp_stress_cpt30_aug": 0.764, "hyp_stress_cpt30_gbm": 0.679, "hyp_stress_cpt30_mlp": 0.545,
    "hyp_stress_cptlost_fixed": 0.502, "hyp_stress_cptlost_aug": 0.561,
    "stab_top1_same_bootstrap_hyp": 0.53, "stab_top1_same_bootstrap_eeg": 0.70,
    "conformal_coverage_hyp": 0.88, "conformal_coverage_eeg": 0.91,
}
