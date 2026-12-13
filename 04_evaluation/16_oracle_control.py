"""
FLASHNet — Oracle control for the physics-constrained network (Path B)
=====================================================================
Question: can the analytical oxygen-depletion layer used inside Path B
reproduce the reference FMF maps at all, if it is given the TRUE tissue
physiology instead of the network's latent estimates?

  * Part 1 (no patient data): for every tissue class, dose level and dose
    rate, compare the FMF of the numerical reference solver (same scheme as
    03_generate_fmf_reference.py) with the FMF of the Path B layer evaluated
    with the true (pO2_cap, spacing, m) of that tissue.
  * Part 2 (test patients): build an "oracle" FMF map by evaluating the Path B
    layer voxel-wise with the true tissue parameters and the voxel dose, and
    compute its per-patient MAE against the reference maps with the same
    evaluation mask as 11_inference_and_metrics.py (dose > 0.5 Gy, non-air,
    at least 50 voxels).

If the oracle error is of the same size as Path B's error, Path B's deficit is
explained by the mismatch between its analytical layer and the reference
solver, not by the difficulty of inferring physiology from CT.

Output: oracle_tissue_level.csv, oracle_patient_level.csv, oracle_summary.json
Requirements: pip install numpy pandas
"""

import os
import json
import numpy as np
import pandas as pd

# ── Paths (Part 2 only; leave empty to run Part 1 only) ──
PROCESSED_DIR = ""  # folder of processed patient volumes <pid>.npz (02_extract_and_classify.py)
FMF_DIR = ""        # folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py)
SPLIT_PATH = ""     # split.npy with the fixed train/val/test split
SAVE_DIR = "."      # output folder

# ── Constants: identical to 03_generate_fmf_reference.py and the Path B layer ──
ALPHA = 1.3
D_O2 = 2.0e-5
K_M = 0.5 * ALPHA
G_RAD = 0.5
OER_MAX = 3.0
K_OER = 3.0 * ALPHA
PATHB_DEPLETION_FRACTION = 0.75   # C_dep = C_ss - 0.75 * g * D in the Path B layer
CAPILLARY_RADIUS_UM = None        # must equal the value used in 03
STEADY_TOL = 1e-5
STEADY_MAX_ITER = 10000           # must equal the value used in 03

# ── Physiology table: COPY the table used in 03_generate_fmf_reference.py ──
# class id: (pO2_cap mmHg, FULL intercapillary distance μm, m μM/s)
TISSUE_PHYSIOLOGY = {
    0: (0.0, 0.0, 0.0), 1: (20.0, 300.0, 2.0), 2: (40.0, 0.0, 0.0), 3: (35.0, 200.0, 20.0),
    4: (25.0, 300.0, 10.0), 5: (20.0, 350.0, 8.0), 6: (8.0, 500.0, 25.0), 7: (30.0, 250.0, 15.0),
    8: (30.0, 200.0, 12.0), 9: (25.0, 250.0, 8.0), 10: (5.0, 600.0, 2.0), 11: (30.0, 250.0, 10.0),
}
TISSUE_NAMES = {0: "air", 1: "bone", 2: "csf", 3: "gray_matter", 4: "white_matter", 5: "edema",
                6: "tumor", 7: "brainstem", 8: "optic_struct", 9: "eye", 10: "lens", 11: "other_tissue"}
FMF_ONE_CLASSES = (0, 2, 6)       # air, CSF, tumor: FMF = 1 in the reference maps

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]
EVAL_CONFIGS = [("d2_r400", 2.0, 400.0), ("d5_r400", 5.0, 400.0), ("d8_r400", 8.0, 400.0),
                ("d12_r400", 12.0, 400.0), ("d8_r40", 8.0, 40.0), ("d8_r100", 8.0, 100.0),
                ("d8_r200", 8.0, 200.0)]


def oer(c):
    c = np.maximum(c, 0.0)
    return (OER_MAX * c + K_OER) / (c + K_OER)


# ── Reference solver (same scheme as solve_flash_1d in 03) ──
def _grid(R, n):
    if CAPILLARY_RADIUS_UM is None:
        dr = R / n
        r = np.linspace(dr / 2, R, n)
    else:
        r = np.linspace(CAPILLARY_RADIUS_UM * 1e-4, R, n)
        dr = r[1] - r[0]
    return dr, r


def solver_fmf(po2_cap, spacing_um, m, dose_rate, dose, n=50):
    if spacing_um <= 0 or po2_cap <= 0:
        return 1.0
    c_cap = po2_cap * ALPHA
    R = spacing_um / 2 * 1e-4
    dr, r = _grid(R, n)
    ri, w = r[1:-1], r * dr

    def step(C, dt, rad):
        ci = C[1:-1]
        d2 = (C[2:] - 2 * ci + C[:-2]) / dr ** 2
        d1 = (C[2:] - C[:-2]) / (2 * dr * ri)
        met = np.where(ci > 0, m * ci / (ci + K_M), 0.0)
        new = C.copy()
        new[1:-1] = ci + dt * (D_O2 * (d2 + d1) - met - rad)
        new[0], new[-1] = c_cap, new[-2]
        return np.maximum(new, 0.0)

    dt_s = 0.3 * dr ** 2 / D_O2
    C = np.full(n, c_cap)
    for it in range(STEADY_MAX_ITER):
        old, C = C, step(C, dt_s, 0.0)
        if it > 200 and np.max(np.abs(C - old)) < STEADY_TOL:
            break
    c_ss = float(np.sum(C * w) / np.sum(w))
    t = dose / dose_rate
    dt = min(dt_s, t / 200)
    k = max(int(np.ceil(t / dt)), 50)
    dt = t / k
    for _ in range(k):
        C = step(C, dt, G_RAD * dose_rate)
    c_dep = float(np.sum(C * w) / np.sum(w))
    o_s = float(oer(c_ss))
    return 1.0 if o_s < 1.001 else float(np.clip(oer(c_dep) / o_s, 0, 1))


# ── Path B analytical layer (numpy copy of the layer in 08_train_pathB) ──
def pathB_layer_fmf(po2_cap, spacing_um, m, dose):
    c_cap = np.asarray(po2_cap, float) * ALPHA
    R = np.asarray(spacing_um, float) * 0.5 * 1e-4
    c_ss = np.maximum(c_cap - np.asarray(m, float) * R ** 2 / (8.0 * D_O2), 0.0)
    c_dep = np.maximum(c_ss - PATHB_DEPLETION_FRACTION * G_RAD * np.asarray(dose, float), 0.0)
    return np.clip(oer(c_dep) / (oer(c_ss) + 1e-8), 0.0, 1.0)


def part1():
    rows = []
    for tc, (p, sp, m) in TISSUE_PHYSIOLOGY.items():
        if tc in FMF_ONE_CLASSES or sp <= 0:
            continue
        for d in DOSE_LEVELS:
            for rate in DOSE_RATES:
                ref = solver_fmf(p, sp, m, rate, d)
                orc = float(pathB_layer_fmf(p, sp, m, d))
                rows.append({"tissue": TISSUE_NAMES[tc], "dose_Gy": d, "rate_Gy_s": rate,
                             "FMF_reference_solver": ref, "FMF_pathB_layer_true_params": orc,
                             "abs_diff": abs(orc - ref)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SAVE_DIR, "oracle_tissue_level.csv"), index=False)
    print("\n  PART 1 — tissue level (400 Gy/s)")
    print(df[df.rate_Gy_s == 400].pivot(index="tissue", columns="dose_Gy", values="abs_diff").round(4).to_string())
    return df


def part2():
    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    lut = np.array([TISSUE_PHYSIOLOGY[k] for k in range(12)], float)
    rows = []
    for pid in split["test"]:
        try:
            proc = np.load(os.path.join(PROCESSED_DIR, f"{pid}.npz"), allow_pickle=True)
            fm = np.load(os.path.join(FMF_DIR, f"{pid}_fmf.npz"), allow_pickle=True)
        except Exception as e:
            print(f"    {pid}: skipped ({e})")
            continue
        tissue = proc["tissue_map"].astype(np.int64).clip(0, 11)
        dn = fm["dose_normalized"].astype(np.float32)
        for cfg, dl, dr_ in EVAL_CONFIGS:
            ref = fm[cfg].astype(np.float32)
            dose = dn * dl
            p, sp, m = lut[tissue, 0], lut[tissue, 1], lut[tissue, 2]
            orc = pathB_layer_fmf(p, sp, m, dose)
            orc[np.isin(tissue, FMF_ONE_CLASSES) | (dose < 0.5)] = 1.0
            valid = (dose > 0.5) & (tissue != 0)
            if valid.sum() < 50:
                continue
            rows.append({"pid": pid, "config": cfg, "oracle_mae": float(np.abs(orc - ref)[valid].mean())})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(SAVE_DIR, "oracle_patient_level.csv"), index=False)
    summ = df.groupby("config")["oracle_mae"].agg(["mean", "std", "count"])
    print("\n  PART 2 — per-patient MAE of the oracle map vs the reference maps")
    print(summ.round(4).to_string())
    return summ


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    t = part1()
    out = {"tissue_level_mean_abs_diff_by_dose_400Gy_s":
           t[t.rate_Gy_s == 400].groupby("dose_Gy")["abs_diff"].mean().to_dict()}
    if PROCESSED_DIR and FMF_DIR and SPLIT_PATH:
        out["patient_level_oracle_mae"] = part2()["mean"].to_dict()
    else:
        print("\n  PART 2 skipped: set PROCESSED_DIR, FMF_DIR and SPLIT_PATH to run it.")
    with open(os.path.join(SAVE_DIR, "oracle_summary.json"), "w") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
