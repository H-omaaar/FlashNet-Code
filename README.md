# FlashNet-Code
Deep learning surrogate for the oxygen-depletion model of FLASH radiotherapy: voxel-wise prediction of the FLASH modifying factor from CT and dose, comparing an unconstrained 3D U-Net with a physics-constrained network. Code for the PMB manuscript.
# FLASHNet-Surrogate

Code for the manuscript **"Fast voxel-wise prediction of the FLASH sparing effect from CT: a deep learning surrogate for the oxygen-depletion model"** (Physics in Medicine & Biology, under review).

FLASHNet predicts the voxel-wise FLASH modifying factor (FMF) from a planning CT, the physical dose and a tissue-class map, conditioned on the dose level and dose rate. Two networks are compared:

- **Path A**, an unconstrained 3D U-Net that regresses the FMF directly.
- **Path B**, a physics-constrained network that predicts latent physiology (pO₂, intercapillary spacing and metabolic rate) and passes it through an analytical oxygen-depletion layer.

Every script is self-contained: it runs as a single Python file or a single Jupyter or Kaggle cell. **All paths are empty.** Fill in the variables marked `# REQUIRED` at the top of each script before running it.

## Data

The patient data come from the public **Burdenko-GBM-Progression** collection of The Cancer Imaging Archive ([doi:10.7937/E1QP-D183](https://doi.org/10.7937/E1QP-D183)). Download it with the NBIA Data Retriever and point `DATA_ROOT` in steps 01–02 to the folder that contains the patient folders. No patient data are included in this repository.

## Pipeline

| Step | Script | What it does | Paper |
|---|---|---|---|
| 01 | `01_data/01_data_audit.py` | Lists the DICOM modalities available for each patient | §2.1 |
| 02 | `01_data/02_extract_and_classify.py` | CT, RT dose and RT structures → 2 mm volumes and a 12-class tissue map (`<pid>.npz`) | §2.1 |
| 03 | `02_reference/03_generate_fmf_reference.py` | Reference FMF maps from the radial reaction–diffusion solver: 4 dose levels × 4 dose rates (`<pid>_fmf.npz`) | §2.2 |
| 04 | `02_reference/04_solver_convergence.py` | Grid and time-step convergence of the solver, and tissue-mean baseline pO₂ (no patient data needed) | §2.2, Table 1 |
| 05 | `02_reference/05_generate_heterogeneous_reference.py` | Reference maps with voxel-heterogeneous physiology (spatially correlated log-normal field) | §3.9 |
| 06 | `02_reference/06_generate_perturbed_reference.py` | Reference maps with perturbed model constants | §4 |
| 00 | `03_training/00_make_split.py` | Fixed patient-level split (`split.npy`: 131 / 18 / 19) | §2.1 |
| 07 | `03_training/07_train_pathA_unconstrained.py` | Trains Path A (`VARIANT`, `SEED`, `FMF_LOWER`) | §2.3–2.4 |
| 08 | `03_training/08_train_pathB_physics_constrained.py` | Trains Path B (`VARIANT`, `SEED`) | §2.3–2.4 |
| 09 | `03_training/09_train_ablation.py` | Ablations (`MODE` = `full`, `no_physics`, `no_film` or `physics_as_loss`) | §3.6, Fig. 8 |
| 10 | `03_training/10_train_generalization_heldout_12Gy.py` | Trains on 2, 5 and 8 Gy and tests on held-out 12 Gy | supplementary analysis |
| 11 | `04_evaluation/11_inference_and_metrics.py` | Test-set inference: per-patient metrics, dose and dose-rate sweeps, DVHs, figure volumes (`flashnet_metrics_v2.json`) | §3.1–3.5, §3.7 |
| 12 | `04_evaluation/12_statistics.py` | Table 2: per-patient MAE, BCa CIs, Wilcoxon tests, Holm–Bonferroni, rank-biserial r, Bland–Altman | §2.5, §3.2–3.3 |
| 13 | `04_evaluation/13_evaluate_robustness_variant.py` | Path A vs Path B on the heterogeneous or perturbed reference maps | §3.9 |
| 14 | `04_evaluation/14_latent_physiology_validation.py` | Path B latent pO₂ per tissue vs the assigned values | §3.6 |
| 15 | `04_evaluation/15_latent_identifiability.py` | Path B latent pO₂, spacing and m vs the assigned values; Spearman correlations between the latent maps | §3.6 |
| 16 | `04_evaluation/16_oracle_control.py` | Path B's analytical layer run with the TRUE physiology vs the reference solver | §3.6 |
| 17 | `04_evaluation/17_timing_benchmark.py` | Runtime of the PDE solver, the analytical evaluation and the networks | §3.8, Fig. 11 |
| 18 | `05_figures/18_fig01_architecture.py` | Figure 1 (architecture) | Fig. 1 |
| 19 | `05_figures/19_figures_main.py` | Qualitative panel, accuracy, Bland–Altman, dose and dose-rate dependence, organ-at-risk DVH, speed, per-patient consistency | Figs 2–4, 6, 7, 9, 11 |
| 20 | `05_figures/20_figures_supplementary.py` | Residuals, calibration, ablation summary, reference physiology vs literature | Figs 4–5, 8, 10 |
| 21 | `05_figures/21_fig12_robustness.py` | Per-class vs heterogeneous reference maps | Fig. 12 |

`legacy/` holds earlier versions that are kept for transparency and are not needed to reproduce the paper:

- the first physics model, trained without latent anchoring, with its validation script;
- version 1 of the inference and figure scripts.

## Typical run order

```text
01 → 02 → 03 → 04 → 00
07 and 08 (SEED = 42, 43, 44)
09 (each MODE) → 10
11 → 12 → 14 → 15 → 16 → 17
05 → 07 and 08 with VARIANT = "HET" → 13
06 → 07 and 08 with VARIANT = "PERT" → 13
18 → 19 → 20 → 21
```

`00_make_split.py` writes `split.npy` (131 training / 18 validation / 19 test patients). Pass the same file to every later script so that all models share one patient split.

## Settings that must stay consistent

- **Physiology table.** The table `TISSUE_PHYSIOLOGY` (capillary pO₂ in mmHg, **full** intercapillary distance in µm, metabolic rate in µM s⁻¹) must be identical in scripts 03, 04, 05, 06, 15, 16 and 17. `REFERENCE_PO2` in 08, 14 and 15 must equal its pO₂ column. The solver uses the Krogh radius R = spacing / 2.
- **Physical constants**, identical everywhere:
  - O₂ solubility α = 1.3 µM mmHg⁻¹
  - D = 2.0 × 10⁻⁵ cm² s⁻¹
  - K_m = 0.5 mmHg
  - g = 0.5 µM Gy⁻¹
  - OER_max = 3.0, K_OER = 3 mmHg
- **Solver geometry.** `CAPILLARY_RADIUS_UM = None` reproduces the original grid, where the inner node sits at Δr/2. For new runs, set it to 3–5 µm so that the FMF does not depend on the grid, and raise `STEADY_MAX_ITER` to about 200 000. Use the same values in 04 and 16, and check the result with 04.
- **Dose scaling.** The clinical dose is normalized to its maximum and multiplied by the nominal dose level: D = D_clinical / D_max × d.
- **FMF = 1 classes.** Air, CSF and tumor voxels, and voxels below 0.5 Gy, are set to FMF = 1.

## Training settings as implemented

| | Path A (07) | Path B (08) |
|---|---|---|
| Loss | MSE on FMF | MSE on FMF + 0.3 × MSE on pO₂ in the anchor tissues (CSF, bone, gray and white matter) |
| Output | sigmoid scaled to [FMF_LOWER, 1], default 0.5 | analytical layer: C_ss = C_cap − mR²/(8D), C_dep = C_ss − 0.75·g·D, FMF = OER(C_dep)/OER(C_ss); the dose rate is not used |
| Latent ranges | – | pO₂ 0–60 mmHg, spacing 50–600 µm, m 0.5–30 µM s⁻¹ |
| Optimizer | Adam, learning rate 1e-4, halved after 7 epochs without improvement | Adam, learning rate 1e-4, halved after 7 epochs without improvement |
| Epochs and early stopping | up to 70, patience 14 | up to 80, patience 15 |
| Patches | 64³, batch 2, random flips | 64³, batch 2, random flips |
| Conditioning | FiLM on (dose level / 15, dose rate / 500) in every residual block | FiLM on (dose level / 15, dose rate / 500) in every residual block |


