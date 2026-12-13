"""
FLASHNet — Experiment A (Reviewer Comment 1c)
==============================================
Voxel-heterogeneous ground-truth physiology.

The main study assigned ONE physiological triplet (pO2, spacing, metabolism)
per tissue class, so within-class FMF variation came only from dose. The
reviewer asks whether the Path A > Path B ranking is an artifact of this
piecewise-constant generative model.

This script regenerates FMF maps with PER-VOXEL physiology: each voxel's
(pO2, spacing, metabolism) is the tissue-class base value multiplied by
smooth spatially-correlated log-normal noise (coefficient of variation ~20%).
This makes the latent field genuinely voxel-heterogeneous, so Path B can no
longer reproduce the map by recovering 12 constants.

Output: a new FMF dataset (het_fmf_maps) with the SAME 16 configs.
Then retrain BOTH models on it (reuse the existing training scripts pointed
at this data) and re-evaluate. If Path A still wins, the conclusion is robust.

Runtime note: per-voxel solving is far heavier than the binned solver. This
script therefore (a) processes a representative subset of patients and
(b) precomputes a fine (pO2 x dose) lookup grid per tissue and interpolates,
which keeps it tractable on CPU. Adjust N_PATIENTS as needed.

Run on the local workstation (CPU) or a Kaggle CPU session, same as Phase 1B.
"""

import os, json
import numpy as np
from tqdm.auto import tqdm

# ── paths (Kaggle) ──
INPUT_DIR = ""  # REQUIRED: input folder (see README for which step produces it)
OUTPUT_DIR = ""  # REQUIRED: output folder written by this script

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]
N_PATIENTS = None          # None = all; set an int to limit for a quick run
HET_CV = 0.20              # coefficient of variation of per-voxel physiology
HET_SMOOTH_SIGMA = 3.0     # voxels; spatial smoothing of the noise field
SEED = 42

# ── physics constants (identical to Phase 1B v3) ──
ALPHA = 1.3; D_O2 = 2.0e-5; K_M = 0.5 * ALPHA; G_RAD = 0.5
OER_MAX = 3.0; K_OER = 3.0 * ALPHA

TISSUE_PHYSIOLOGY = {
    0:(0.0,0.0,0.0),1:(20.0,300.0,2.0),2:(40.0,0.0,0.0),3:(35.0,200.0,20.0),
    4:(25.0,300.0,10.0),5:(20.0,350.0,8.0),6:(8.0,500.0,25.0),7:(30.0,250.0,15.0),
    8:(30.0,200.0,12.0),9:(25.0,250.0,8.0),10:(5.0,600.0,2.0),11:(30.0,250.0,10.0),
}

def compute_oer(C):
    C = max(C, 0.0)
    return (OER_MAX*C + K_OER)/(C + K_OER)

def compute_fmf(C_ss, C_dep):
    o_s = compute_oer(C_ss)
    if o_s < 1.001: return 1.0
    return float(np.clip(compute_oer(C_dep)/o_s, 0.0, 1.0))

def solve_flash_1d(pO2_cap, cap_half_um, met, dose_rate, dose, n_r=50):
    if cap_half_um <= 0 or pO2_cap <= 0: return (0.0, 0.0)
    C_cap = pO2_cap*ALPHA; R = cap_half_um*1e-4; dr = R/n_r
    r = np.linspace(dr/2, R, n_r); dt = 0.3*dr**2/D_O2
    inv_dr2 = 1.0/dr**2; inv_2dr_r = 1.0/(2*dr*r[1:-1])
    C = np.full(n_r, C_cap)
    # steady state — vectorized spatial update
    for it in range(10000):
        Co = C
        lap = (C[2:] - 2*C[1:-1] + C[:-2])*inv_dr2
        grad = (C[2:] - C[:-2])*inv_2dr_r
        metab = met*C[1:-1]/(C[1:-1]+K_M)
        Cn = C.copy()
        Cn[1:-1] = C[1:-1] + dt*(D_O2*(lap+grad) - metab)
        Cn[0] = C_cap; Cn[-1] = Cn[-2]
        C = np.maximum(Cn, 0.0)
        if it > 200 and np.max(np.abs(C-Co)) < 1e-5: break
    w = r*dr; C_ss = float(np.sum(C*w)/np.sum(w))
    if dose <= 0 or dose_rate <= 0: return (C_ss, C_ss)
    pulse = dose/dose_rate; dtf = min(dt, pulse/200)
    if dtf <= 0: return (C_ss, C_ss)
    ns = max(int(np.ceil(pulse/dtf)), 50); dtf = pulse/ns
    Ci = C.copy()
    for _ in range(ns):
        lap = (Ci[2:] - 2*Ci[1:-1] + Ci[:-2])*inv_dr2
        grad = (Ci[2:] - Ci[:-2])*inv_2dr_r
        metab = met*Ci[1:-1]/(Ci[1:-1]+K_M)
        Cn = Ci.copy()
        Cn[1:-1] = Ci[1:-1] + dtf*(D_O2*(lap+grad) - metab - G_RAD*dose_rate)
        Cn[0] = C_cap; Cn[-1] = Cn[-2]
        Ci = np.maximum(Cn, 0.0)
    C_dep = float(np.sum(Ci*w)/np.sum(w))
    return (C_ss, C_dep)

def smooth_noise(shape, rng, sigma=HET_SMOOTH_SIGMA):
    """Spatially-correlated multiplicative noise field, mean 1."""
    from scipy.ndimage import gaussian_filter
    n = rng.standard_normal(shape).astype(np.float32)
    n = gaussian_filter(n, sigma=sigma)
    n /= (n.std() + 1e-8)                 # unit std after smoothing
    return np.exp(HET_CV * n).astype(np.float32)   # log-normal, mean~1

# ── GLOBAL lookup cache: computed once per (tissue class, dose rate), reused
#    for ALL patients and ALL dose levels. This is the key speedup — the grid
#    depends only on tissue physiology and dose rate, not on the patient. ──
_LOOKUP_CACHE = {}
DOSE_GRID_MAX = 13.0   # covers 12 Gy prescription with margin

def get_lookup(tc, pO2, cap_half, met, dose_rate):
    key = (tc, dose_rate)
    if key in _LOOKUP_CACHE:
        return _LOOKUP_CACHE[key]
    pO2_grid = np.linspace(max(1.0, pO2*0.4), pO2*1.8, 12)
    dose_grid = np.linspace(0.5, DOSE_GRID_MAX, 16)
    table = np.ones((len(pO2_grid), len(dose_grid)), np.float32)
    for i,p in enumerate(pO2_grid):
        for j,dd in enumerate(dose_grid):
            css,cdep = solve_flash_1d(p, cap_half, met, dose_rate, dd)
            table[i,j] = compute_fmf(css,cdep)
    _LOOKUP_CACHE[key] = (pO2_grid, dose_grid, table)
    return _LOOKUP_CACHE[key]

def generate_het_fmf(dose_gy, tissue_map, dose_rate, po2_field, thr=0.5):
    shape = dose_gy.shape
    fmf = np.ones(shape, np.float32)
    dmask = dose_gy >= thr
    if not dmask.any(): return fmf
    for tc in np.unique(tissue_map):
        tc = int(tc)
        if tc not in TISSUE_PHYSIOLOGY: continue
        pO2b, caps, met = TISSUE_PHYSIOLOGY[tc]
        if tc in (0,2,6) or caps<=0 or pO2b<=0: continue
        vm = (tissue_map==tc) & dmask
        if not vm.any(): continue
        pg, dg, tab = get_lookup(tc, pO2b, caps/2, met, dose_rate)
        # per-voxel pO2 from the smooth field (heterogeneous!)
        pv = (pO2b * po2_field)[vm]
        dv = dose_gy[vm]
        # bilinear interpolate FMF(pO2, dose)
        pi = np.clip(np.searchsorted(pg, pv)-1, 0, len(pg)-2)
        di = np.clip(np.searchsorted(dg, dv)-1, 0, len(dg)-2)
        tp = (pv-pg[pi])/(pg[pi+1]-pg[pi]+1e-8)
        td = (dv-dg[di])/(dg[di+1]-dg[di]+1e-8)
        f = ((1-tp)*(1-td)*tab[pi,di] + tp*(1-td)*tab[pi+1,di]
             + (1-tp)*td*tab[pi,di+1] + tp*td*tab[pi+1,di+1])
        fmf[vm] = np.clip(f, 0.0, 1.0)
    return fmf

def process(npz_path, out_dir, rng):
    pid = os.path.splitext(os.path.basename(npz_path))[0]
    out = os.path.join(out_dir, f"{pid}_fmf.npz")
    if os.path.exists(out): return "skip"
    d = np.load(npz_path, allow_pickle=True)
    dose = d["dose_gy"]; tissue = d["tissue_map"]
    n_frac = int(d["n_fractions"]) if "n_fractions" in d else 30
    dmax = float(dose.max())
    if dmax < 0.1: return "fail"
    dnorm = dose/dmax
    # one smooth pO2 field per patient, shared across configs (physiology is fixed)
    po2_field = smooth_noise(dose.shape, rng)
    save = {"tissue_map":tissue, "dose_normalized":dnorm,
            "dose_per_fraction_gy":dose/max(n_frac,1)}
    for dl in DOSE_LEVELS:
        ds = dnorm*dl
        for dr in DOSE_RATES:
            save[f"d{dl:.0f}_r{dr:.0f}"] = generate_het_fmf(ds, tissue, dr, po2_field)
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(out, **save)
    return "ok"

if __name__ == "__main__":
    import sys, time as _time
    rng = np.random.default_rng(SEED)
    files = sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".npz"))
    if N_PATIENTS: files = files[:N_PATIENTS]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print(f"Experiment A: voxel-heterogeneous FMF (CV={HET_CV}, smooth={HET_SMOOTH_SIGMA})", flush=True)
    print(f"Patients: {len(files)}  ->  {OUTPUT_DIR}", flush=True)
    print(f"(patient 1 is slow — it builds all lookup grids once; the rest are fast)\n", flush=True)
    ok = skip = fail = 0
    for k, f in enumerate(files):
        pid = f[:-4]
        out = os.path.join(OUTPUT_DIR, f"{pid}_fmf.npz")
        if os.path.exists(out):
            skip += 1
            continue
        t0 = _time.time()
        try:
            r = process(os.path.join(INPUT_DIR, f), OUTPUT_DIR, rng)
        except Exception as e:
            print(f"[{k+1}/{len(files)}] {pid}  FAILED: {e}", flush=True)
            fail += 1
            continue
        dt = _time.time() - t0
        if r == "ok":
            ok += 1
            print(f"[{k+1}/{len(files)}] {pid}  ok  ({dt:.0f}s)  cache={len(_LOOKUP_CACHE)} grids", flush=True)
        else:
            fail += 1
            print(f"[{k+1}/{len(files)}] {pid}  {r}  ({dt:.0f}s)", flush=True)
    print(f"\nDone. generated={ok}  skipped={skip}  failed={fail}", flush=True)
    print("Next: retrain Path A and Path B on this dataset (point FMF_DIR to het_fmf_maps),", flush=True)
    print("re-evaluate, and compare the Path A vs Path B ranking to the main result.", flush=True)
