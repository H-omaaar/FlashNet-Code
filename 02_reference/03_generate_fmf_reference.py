"""
FLASHNet Phase 1B v3 — FMF Ground Truth Generation (FIXED)
============================================================
Generates ground-truth FLASH Modifying Factor maps using the
radiolytic oxygen depletion PDE (Pratx & Kapp 2019).

Requirements: pip install numpy tqdm
"""

import os
import numpy as np
from tqdm.auto import tqdm

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
INPUT_DIR = ""  # REQUIRED: input folder (see README for which step produces it)
OUTPUT_DIR = ""  # REQUIRED: output folder written by this script

DOSE_LEVELS_GY = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES_GY_S = [40.0, 100.0, 200.0, 400.0]

# ══════════════════════════════════════════════════════════════
# PHYSICS CONSTANTS (ALL IN μM)
# ══════════════════════════════════════════════════════════════
ALPHA = 1.3
D_O2 = 2.0e-5
K_M = 0.5 * ALPHA
G_RAD = 0.5
# Capillary radius used as the inner boundary of the radial grid (μm).
# None = original behaviour (inner node at dr/2; FMF then depends on the grid,
# see 04_solver_convergence.py). Recommended for new runs: 3-5 μm.
CAPILLARY_RADIUS_UM = None
# Steady-state pseudo-time loop: stop when max |dC| per step < STEADY_TOL (μM)
# or after STEADY_MAX_ITER steps (original: 1e-5 and 10000). With a 3-5 μm
# capillary radius the time step is small; use about 200000 iterations.
STEADY_TOL = 1e-5
STEADY_MAX_ITER = 10000
OER_MAX = 3.0
K_OER = 3.0 * ALPHA

# ──────────────────────────────────────────────────────────────
# PHYSIOLOGY TABLE (pO2_cap mmHg, FULL intercapillary distance um, m uM/s)
# The Krogh radius used by the solver is R = spacing / 2.
# IMPORTANT: keep this table IDENTICAL in 03, 04, 05, 06, 16 and 17,
# and in REFERENCE_PO2 of 08 and 14/15. After generation, check that the
# printed tissue-mean pO2 (validate_physics) is physiological
# (roughly 20-35 mmHg in brain); spacing of ~60-80 um gives this.
# ──────────────────────────────────────────────────────────────
TISSUE_PHYSIOLOGY = {
    0:  (0.0,     0.0,    0.0),
    1:  (20.0,  300.0,    2.0),
    2:  (40.0,    0.0,    0.0),
    3:  (35.0,  200.0,   20.0),
    4:  (25.0,  300.0,   10.0),
    5:  (20.0,  350.0,    8.0),
    6:  (8.0,   500.0,   25.0),
    7:  (30.0,  250.0,   15.0),
    8:  (30.0,  200.0,   12.0),
    9:  (25.0,  250.0,    8.0),
    10: (5.0,   600.0,    2.0),
    11: (30.0,  250.0,   10.0),
}


# ══════════════════════════════════════════════════════════════
# OER / FMF
# ══════════════════════════════════════════════════════════════
def compute_oer(C_uM):
    C = max(C_uM, 0.0)
    return (OER_MAX * C + K_OER) / (C + K_OER)


def compute_fmf(C_steady, C_depleted):
    oer_s = compute_oer(C_steady)
    oer_d = compute_oer(C_depleted)
    if oer_s < 1.001:
        return 1.0
    return max(0.0, min(1.0, oer_d / oer_s))


# ══════════════════════════════════════════════════════════════
# PDE SOLVER
# ══════════════════════════════════════════════════════════════
def solve_flash_1d(pO2_cap_mmHg, cap_half_spacing_um, met_rate,
                    dose_rate, dose_Gy, n_radial=50):
    """
    Solve 1D radial O2 depletion PDE.
    Phase 1: find steady-state O2 profile (metabolism + diffusion).
    Phase 2: irradiate at FLASH rate (add radiolytic term g·ḋ).
    Returns: (C_avg_steady, C_avg_depleted) in μM.
    """
    if cap_half_spacing_um <= 0 or pO2_cap_mmHg <= 0:
        return (0.0, 0.0)

    C_cap = pO2_cap_mmHg * ALPHA
    R = cap_half_spacing_um * 1e-4
    D = D_O2
    m = met_rate
    g = G_RAD

    if CAPILLARY_RADIUS_UM is None:
        # Original grid (used for the first submission): the inner node sits at dr/2,
        # so the effective capillary radius depends on the number of nodes.
        dr = R / n_radial
        r = np.linspace(dr / 2, R, n_radial)
    else:
        # Grid-independent geometry: capillary wall at r_c, outer boundary at R.
        r_c = CAPILLARY_RADIUS_UM * 1e-4
        r = np.linspace(r_c, R, n_radial)
        dr = r[1] - r[0]
    dt_stable = 0.3 * dr**2 / D

    # ── PHASE 1: Steady state (no radiation) ──
    C = np.full(n_radial, C_cap, dtype=np.float64)

    for it in range(STEADY_MAX_ITER):
        C_old = C.copy()
        C_new = C.copy()

        for i in range(1, n_radial - 1):
            d2 = (C[i+1] - 2*C[i] + C[i-1]) / dr**2
            d1 = (C[i+1] - C[i-1]) / (2 * dr * r[i])
            diffusion = D * (d2 + d1)
            metabolism = m * C[i] / (C[i] + K_M) if C[i] > 0 else 0.0
            C_new[i] = C[i] + dt_stable * (diffusion - metabolism)

        C_new[0] = C_cap
        C_new[-1] = C_new[-2]
        C = np.maximum(C_new, 0.0)

        if it > 200 and np.max(np.abs(C - C_old)) < STEADY_TOL:
            break

    C_steady = C.copy()

    weights = r * dr
    w_sum = np.sum(weights)
    C_avg_steady = float(np.sum(C_steady * weights) / w_sum)

    # ── PHASE 2: FLASH irradiation ──
    if dose_Gy <= 0 or dose_rate <= 0:
        return (C_avg_steady, C_avg_steady)

    pulse_duration = dose_Gy / dose_rate
    dt_flash = min(dt_stable, pulse_duration / 200)
    if dt_flash <= 0:
        return (C_avg_steady, C_avg_steady)
    n_steps = max(int(np.ceil(pulse_duration / dt_flash)), 50)
    dt_flash = pulse_duration / n_steps

    C_irr = C_steady.copy()

    for step in range(n_steps):
        C_new = C_irr.copy()
        for i in range(1, n_radial - 1):
            d2 = (C_irr[i+1] - 2*C_irr[i] + C_irr[i-1]) / dr**2
            d1 = (C_irr[i+1] - C_irr[i-1]) / (2 * dr * r[i])
            diffusion = D * (d2 + d1)
            metabolism = m * C_irr[i] / (C_irr[i] + K_M) if C_irr[i] > 0 else 0.0
            radiolysis = g * dose_rate
            C_new[i] = C_irr[i] + dt_flash * (diffusion - metabolism - radiolysis)

        C_new[0] = C_cap
        C_new[-1] = C_new[-2]
        C_irr = np.maximum(C_new, 0.0)

    C_avg_depleted = float(np.sum(C_irr * weights) / w_sum)

    return (C_avg_steady, C_avg_depleted)


# ══════════════════════════════════════════════════════════════
# PHYSICS VALIDATION
# ══════════════════════════════════════════════════════════════
def validate_physics():
    print("  ╔══════════════════════════════════════════════════════════╗")
    print("  ║           PHYSICS VALIDATION — FMF TABLE                ║")
    print("  ╠══════════════════════════════════════════════════════════╣")

    test_cases = [
        ("Gray matter",  3,  [2.0, 8.0, 12.0], [100.0, 400.0]),
        ("White matter", 4,  [2.0, 8.0, 12.0], [100.0, 400.0]),
        ("Brainstem",    7,  [2.0, 8.0],        [100.0, 400.0]),
        ("Optic nerve",  8,  [2.0, 8.0],        [100.0, 400.0]),
    ]

    all_ok = True
    for tissue_name, tc, doses, rates in test_cases:
        pO2, cap_sp, met = TISSUE_PHYSIOLOGY[tc]
        print(f"\n  {tissue_name}: pO2={pO2} mmHg, spacing={cap_sp} μm, met={met} μM/s")

        C_ss, _ = solve_flash_1d(pO2, cap_sp / 2, met, 0, 0)
        print(f"    Steady-state O2 (vol-avg): {C_ss:.1f} μM ({C_ss/ALPHA:.1f} mmHg)")

        for dose in doses:
            fmf_row = []
            for rate in rates:
                C_ss2, C_dep = solve_flash_1d(pO2, cap_sp / 2, met, rate, dose)
                fmf = compute_fmf(C_ss2, C_dep)
                fmf_row.append(f"{fmf:.3f}")

            rate_labels = "  ".join([f"{r:.0f}Gy/s" for r in rates])
            fmf_str = "  ".join(fmf_row)
            print(f"    {dose:.0f} Gy:  [{rate_labels}] → FMF = [{fmf_str}]")

            for i, fs in enumerate(fmf_row):
                if dose >= 8.0 and rates[i] >= 400.0 and float(fs) > 0.98:
                    all_ok = False

    print(f"\n  ╠══════════════════════════════════════════════════════════╣")
    if all_ok:
        print(f"  ║  ✓ Physics producing meaningful FLASH effects.         ║")
    else:
        print(f"  ║  ✗ Some high-dose/high-rate FMF still too high.        ║")
    print(f"  ╚══════════════════════════════════════════════════════════╝\n")
    return all_ok


# ══════════════════════════════════════════════════════════════
# FMF MAP GENERATION
# ══════════════════════════════════════════════════════════════
def generate_fmf_map(dose_gy, tissue_map, dose_rate, dose_threshold=0.5):
    shape = dose_gy.shape
    fmf_map = np.ones(shape, dtype=np.float32)

    dose_mask = dose_gy >= dose_threshold
    if not dose_mask.any():
        return fmf_map

    for tc in np.unique(tissue_map):
        tc = int(tc)
        if tc not in TISSUE_PHYSIOLOGY:
            continue
        pO2_cap, cap_sp, met = TISSUE_PHYSIOLOGY[tc]

        if tc in (0, 2, 6) or cap_sp <= 0 or pO2_cap <= 0:
            continue

        voxel_mask = (tissue_map == tc) & dose_mask
        if not voxel_mask.any():
            continue

        doses = dose_gy[voxel_mask]

        d_min, d_max = max(dose_threshold, doses.min()), doses.max()
        dose_bins = np.arange(d_min, d_max + 0.5, 0.5)
        if len(dose_bins) < 2:
            dose_bins = np.array([d_min, d_max + 0.01])
        digitized = np.clip(np.digitize(doses, dose_bins) - 1, 0, len(dose_bins) - 1)

        fmf_lookup = {}
        for bi in np.unique(digitized):
            bin_dose = dose_bins[min(int(bi), len(dose_bins) - 1)]
            C_ss, C_dep = solve_flash_1d(pO2_cap, cap_sp / 2, met, dose_rate, bin_dose)
            fmf_lookup[int(bi)] = compute_fmf(C_ss, C_dep)

        fmf_values = np.array([fmf_lookup.get(int(b), 1.0) for b in digitized], dtype=np.float32)
        fmf_map[voxel_mask] = fmf_values

    return fmf_map


# ══════════════════════════════════════════════════════════════
# PROCESS ONE PATIENT
# ══════════════════════════════════════════════════════════════
def process_patient(npz_path, output_dir):
    patient_id = os.path.splitext(os.path.basename(npz_path))[0]
    out_path = os.path.join(output_dir, f"{patient_id}_fmf.npz")

    if os.path.exists(out_path):
        return {"patient_id": patient_id, "status": "skipped"}

    data = np.load(npz_path, allow_pickle=True)
    dose_gy = data["dose_gy"]
    tissue_map = data["tissue_map"]
    n_frac = int(data["n_fractions"]) if "n_fractions" in data else 30

    dose_max = float(np.max(dose_gy))
    if dose_max < 0.1:
        return {"patient_id": patient_id, "status": "FAILED: zero dose"}
    dose_normalized = dose_gy / dose_max

    save_dict = {"tissue_map": tissue_map}
    stats = {}

    for dose_level in DOSE_LEVELS_GY:
        dose_scaled = dose_normalized * dose_level

        for dose_rate in DOSE_RATES_GY_S:
            config_key = f"d{dose_level:.0f}_r{dose_rate:.0f}"
            fmf = generate_fmf_map(dose_scaled, tissue_map, dose_rate)
            save_dict[config_key] = fmf

            mask = (tissue_map != 6) & (tissue_map != 0) & (dose_scaled >= 0.5)
            if mask.any():
                vals = fmf[mask]
                stats[config_key] = {
                    "mean": round(float(np.mean(vals)), 4),
                    "min": round(float(np.min(vals)), 4),
                    "pct_below_95": round(float(np.mean(vals < 0.95) * 100), 1),
                    "pct_below_90": round(float(np.mean(vals < 0.90) * 100), 1),
                }

    save_dict["dose_per_fraction_gy"] = dose_gy / max(n_frac, 1)
    save_dict["dose_normalized"] = dose_normalized

    os.makedirs(output_dir, exist_ok=True)
    np.savez_compressed(out_path, **save_dict)

    return {"patient_id": patient_id, "status": "OK",
            "shape": list(dose_gy.shape), "stats": stats}


# ══════════════════════════════════════════════════════════════
# RUN
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    n_configs = len(DOSE_LEVELS_GY) * len(DOSE_RATES_GY_S)

    print(f"\nFLASHNet Phase 1B v3: FMF Ground Truth (FIXED)")
    print(f"Input:       {INPUT_DIR}")
    print(f"Output:      {OUTPUT_DIR}")
    print(f"Dose levels: {DOSE_LEVELS_GY} Gy")
    print(f"Dose rates:  {DOSE_RATES_GY_S} Gy/s")
    print(f"Configs:     {n_configs} per patient\n")

    ok = validate_physics()
    if not ok:
        print("  WARNING: Physics validation shows weak FLASH effects.")
        print("  Continuing — check per-patient stats carefully.\n")

    npz_files = sorted([
        os.path.join(INPUT_DIR, f) for f in os.listdir(INPUT_DIR)
        if f.endswith(".npz")
    ])
    print(f"  Patients: {len(npz_files)}")
    print(f"  Total FMF maps: {len(npz_files) * n_configs}\n")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    results = []
    for npz_path in tqdm(npz_files, desc="Generating FMF", unit="pt"):
        result = process_patient(npz_path, OUTPUT_DIR)
        results.append(result)

        if len(results) == 1 and result["status"] == "OK":
            tqdm.write(f"\n  First patient: {result['patient_id']}")
            tqdm.write(f"  Shape: {result['shape']}")
            tqdm.write(f"  {'Config':<12s}  {'Mean':>6s}  {'Min':>6s}  {'<0.95':>6s}  {'<0.90':>6s}")
            tqdm.write(f"  {'─'*42}")
            for cfg in sorted(result.get("stats", {}).keys()):
                s = result["stats"][cfg]
                tqdm.write(f"  {cfg:<12s}  {s['mean']:>6.3f}  {s['min']:>6.3f}"
                          f"  {s['pct_below_95']:>5.1f}%  {s['pct_below_90']:>5.1f}%")

    generated = sum(1 for r in results if r["status"] == "OK")
    print(f"\n{'='*55}")
    print(f"  Generated: {generated}/{len(npz_files)}")
    print(f"  Maps:      {generated * n_configs}")
    print(f"  Output:    {OUTPUT_DIR}")
    print(f"{'='*55}")

    import json
    log_path = os.path.join(OUTPUT_DIR, "fmf_log.json")
    with open(log_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"  Log: {log_path}\n")
