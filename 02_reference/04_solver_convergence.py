"""
FLASHNet — Reference-solver convergence test
=============================================
Checks that the reference FMF values produced by 03_generate_fmf_reference.py
do not depend on the numerical discretisation of the radial reaction–diffusion
solver.

The solver below is the SAME scheme as solve_flash_1d() in
03_generate_fmf_reference.py (explicit forward Euler, cylindrical radial grid,
capillary pO2 fixed at the inner node, zero flux at r = R, pseudo-time
stepping to steady state, constant radiolytic term g * dose_rate during the
pulse), written with numpy vector operations and with the grid size, time-step
factor and iteration cap exposed as parameters.

For every tissue class, dose level and dose rate it reports:
  * FMF on grids of 50 (production), 100 and 200 radial nodes,
  * FMF with the time step halved,
  * whether the steady-state loop reached its tolerance before the cap,
  * the tissue-mean steady-state pO2 (mmHg) — use this column in Table 1.

Needs no patient data. Runtime: a few minutes on one CPU core.
Output: solver_convergence.csv and solver_convergence.json in OUTPUT_DIR.

Requirements: pip install numpy pandas
"""

import os
import json
import numpy as np
import pandas as pd

OUTPUT_DIR = "."  # output folder for the CSV / JSON results

# ── Physics constants: identical to 03_generate_fmf_reference.py (μM units) ──
ALPHA = 1.3            # μM per mmHg (O2 solubility)
D_O2 = 2.0e-5          # cm^2 s^-1
K_M = 0.5 * ALPHA      # μM (Michaelis constant, 0.5 mmHg)
G_RAD = 0.5            # μM Gy^-1 (radiolytic O2 consumption)
OER_MAX = 3.0
K_OER = 3.0 * ALPHA    # μM (3 mmHg)
# Must equal CAPILLARY_RADIUS_UM in 03_generate_fmf_reference.py.
# None = original grid (inner node at dr/2): FMF is then grid-dependent.
CAPILLARY_RADIUS_UM = None

# ── Physiology table: COPY the table used in 03_generate_fmf_reference.py ──
# (pO2_cap mmHg, FULL intercapillary distance μm, metabolic rate μM/s)
TISSUE_PHYSIOLOGY = {
    "bone":          (20.0, 300.0,  2.0),
    "gray_matter":   (35.0, 200.0, 20.0),
    "white_matter":  (25.0, 300.0, 10.0),
    "edema":         (20.0, 350.0,  8.0),
    "brainstem":     (30.0, 250.0, 15.0),
    "optic_struct":  (30.0, 200.0, 12.0),
    "eye":           (25.0, 250.0,  8.0),
    "lens":          ( 5.0, 600.0,  2.0),
    "other_tissue":  (30.0, 250.0, 10.0),
}

DOSE_LEVELS_GY = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES_GY_S = [40.0, 100.0, 200.0, 400.0]

GRIDS = [50, 100, 200]          # 50 = production grid
DT_FACTORS = [1.0, 0.5]         # 1.0 = production time step
MAX_ITER = 10000                # production iteration cap (= STEADY_MAX_ITER in 03)
TOL = 1e-5                      # production steady-state tolerance (μM)


def oer(c):
    c = max(c, 0.0)
    return (OER_MAX * c + K_OER) / (c + K_OER)


def fmf_from(c_ss, c_dep):
    o_s = oer(c_ss)
    if o_s < 1.001:
        return 1.0
    return max(0.0, min(1.0, oer(c_dep) / o_s))


def _grid(half_spacing_um, n_radial):
    R = half_spacing_um * 1e-4
    if CAPILLARY_RADIUS_UM is None:          # original grid of 03 (inner node at dr/2)
        dr = R / n_radial
        r = np.linspace(dr / 2, R, n_radial)
    else:                                     # grid-independent geometry
        r = np.linspace(CAPILLARY_RADIUS_UM * 1e-4, R, n_radial)
        dr = r[1] - r[0]
    return dr, r, r * dr


def _step(C, dt, dr, ri, m, c_cap, rad):
    d2 = (C[2:] - 2 * C[1:-1] + C[:-2]) / dr ** 2
    d1 = (C[2:] - C[:-2]) / (2 * dr * ri)
    ci = C[1:-1]
    met = np.where(ci > 0, m * ci / (ci + K_M), 0.0)
    new = C.copy()
    new[1:-1] = ci + dt * (D_O2 * (d2 + d1) - met - rad)
    new[0] = c_cap
    new[-1] = new[-2]
    return np.maximum(new, 0.0)


def steady_state(po2_cap, half_spacing_um, m, n_radial=50, dt_factor=1.0, max_iter=MAX_ITER, tol=TOL):
    """Phase 1 of solve_flash_1d(): pseudo-time stepping to steady state.
    Returns (C profile, converged, iterations). On refined grids the iteration cap is
    scaled with the number of steps needed (proportional to n_radial^2 / dt_factor)."""
    c_cap = po2_cap * ALPHA
    dr, r, _ = _grid(half_spacing_um, n_radial)
    dt = 0.3 * dr ** 2 / D_O2 * dt_factor
    cap = int(max_iter * (n_radial / 50) ** 2 / dt_factor)
    C = np.full(n_radial, c_cap)
    for it in range(cap):
        C_old = C
        C = _step(C, dt, dr, r[1:-1], m, c_cap, 0.0)
        if it > 200 and np.max(np.abs(C - C_old)) < tol:
            return C, True, it + 1
    return C, False, cap


def pulse(C_ss, po2_cap, half_spacing_um, m, dose_rate, dose, n_radial=50, dt_factor=1.0):
    """Phase 2 of solve_flash_1d(): constant radiolytic consumption during the pulse.
    Returns (mean C at steady state, mean C at the end of the pulse) in μM."""
    c_cap = po2_cap * ALPHA
    dr, r, w = _grid(half_spacing_um, n_radial)
    c_ss = float(np.sum(C_ss * w) / np.sum(w))
    dt_stable = 0.3 * dr ** 2 / D_O2 * dt_factor
    t_pulse = dose / dose_rate
    dt = min(dt_stable, t_pulse / 200)
    n_steps = max(int(np.ceil(t_pulse / dt)), 50)
    dt = t_pulse / n_steps
    C = C_ss.copy()
    for _ in range(n_steps):
        C = _step(C, dt, dr, r[1:-1], m, c_cap, G_RAD * dose_rate)
    return c_ss, float(np.sum(C * w) / np.sum(w))


def main():
    rows = []
    settings = [(50, 1.0), (50, 0.5), (100, 1.0), (200, 1.0)]   # (50, 1.0) = production
    for name, (p, sp, m) in TISSUE_PHYSIOLOGY.items():
        half = sp / 2.0
        ss = {k: steady_state(p, half, m, *k) for k in settings}
        C50, conv50, it50 = ss[(50, 1.0)]
        w = _grid(half, 50)[2]
        mean_ss = float(np.sum(C50 * w) / np.sum(w))
        for d in DOSE_LEVELS_GY:
            for rate in DOSE_RATES_GY_S:
                row = {"tissue": name, "dose_Gy": d, "rate_Gy_s": rate,
                       "mean_pO2_ss_mmHg": round(mean_ss / ALPHA, 2),
                       "ss_converged_at_production_cap": conv50,
                       "ss_iterations_production": it50}
                for (n, f) in settings:
                    cs, cd = pulse(ss[(n, f)][0], p, half, m, rate, d, n, f)
                    row[f"FMF_n{n}_dt{f}"] = fmf_from(cs, cd)
                ref = row["FMF_n50_dt1.0"]
                row["max_abs_dFMF"] = max(abs(row[f"FMF_n{n}_dt{f}"] - ref) for (n, f) in settings[1:])
                rows.append(row)
        print(f"  {name:<14s} mean pO2 {mean_ss / ALPHA:6.2f} mmHg  "
              f"steady state {'converged' if conv50 else 'hit the cap'} after {it50} iterations")
    df = pd.DataFrame(rows)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    df.to_csv(os.path.join(OUTPUT_DIR, "solver_convergence.csv"), index=False)
    summary = {
        "max_abs_dFMF_overall": float(df["max_abs_dFMF"].max()),
        "median_abs_dFMF": float(df["max_abs_dFMF"].median()),
        "tissues_not_converged": sorted(df.loc[~df["ss_converged_at_production_cap"], "tissue"].unique().tolist()),
        "mean_pO2_ss_mmHg": df.groupby("tissue")["mean_pO2_ss_mmHg"].first().to_dict(),
    }
    with open(os.path.join(OUTPUT_DIR, "solver_convergence.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n  Largest |dFMF| over grid and time-step refinement:", f"{summary['max_abs_dFMF_overall']:.2e}")
    print("  Median |dFMF|:", f"{summary['median_abs_dFMF']:.2e}")
    print("  Tissues whose steady state hit the iteration cap:", summary["tissues_not_converged"] or "none")


if __name__ == "__main__":
    main()
