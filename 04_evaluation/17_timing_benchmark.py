"""
FLASHNet revision - TIMING & ACCURACY BENCHMARK (reviewer comment 3)  (Kaggle, GPU on)
====================================================================================
One self-contained cell. Measures, on the SAME machine and the SAME test patients:

  (1) PDE solver   - the exact reference generator used for the paper (Phase 1B v3:
                     time-stepped radial reaction-diffusion, solved per tissue class and
                     0.5 Gy dose bin). Measured, not estimated.
  (2) Lookup table - the PDE solved ONCE on a fixed dose grid (0.5 Gy) for every tissue
                     class and dose rate, then evaluated per voxel by linear interpolation.
                     One-off precompute time and per-patient evaluation time are reported.
  (3) Closed form  - direct evaluation of the analytical Eqs (3)-(6) (no dose rate),
                     with the per-class parameters. Fast, but a different model.
  (4) Networks     - Path A (unconstrained) and Path B (physics layer), GPU inference,
                     with preprocessing and host-to-GPU transfer timed separately.

For (2), (3) and (4) the FMF error against the reference maps is reported on the same
voxels used in the paper (dose > 0.5 Gy, non-air), so speed and accuracy are compared
together. Hardware and software versions are printed and saved.

Output: SAVE_DIR/flashnet_timing_benchmark.json  (+ printed summary table)
"""
import os, json, time, platform
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ------------------------------------------------------------------ paths
PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)
CKPT_A = ""  # REQUIRED: trained Path A checkpoint (.pt)
CKPT_B = ""  # REQUIRED: trained Path B checkpoint (.pt)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

# ------------------------------------------------------------------ settings
CONFIG          = ("d8_r400", 8.0, 400.0)   # configuration used for the paper's timing
N_PATIENTS      = 17                         # test patients for lookup/closed-form/network timing+accuracy
N_SOLVER        = 2                          # test patients for the (slow) PDE solver timing
SOLVER_ALL16    = True                       # also time the solver for all 16 configs of 1 patient
NET_REPEATS     = 20
DOSE_LEVELS     = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES      = [40.0, 100.0, 200.0, 400.0]
DEVICE          = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ------------------------------------------------------------------ reference physics (identical to Phase 1B v3)
ALPHA = 1.3; D_O2 = 2.0e-5; K_M = 0.5*ALPHA; G_RAD = 0.5; OER_MAX = 3.0; K_OER = 3.0*ALPHA
TISSUE_PHYSIOLOGY = {   # (pO2_cap mmHg, functional intercapillary spacing um, metabolic rate uM/s)
    0: (0.0, 0.0, 0.0),    1: (20.0, 300.0, 2.0),   2: (40.0, 0.0, 0.0),    3: (35.0, 200.0, 20.0),
    4: (25.0, 300.0, 10.0), 5: (20.0, 350.0, 8.0),  6: (8.0, 500.0, 25.0),  7: (30.0, 250.0, 15.0),
    8: (30.0, 200.0, 12.0), 9: (25.0, 250.0, 8.0),  10: (5.0, 600.0, 2.0),  11: (30.0, 250.0, 10.0)}
SKIP_CLASSES = (0, 2, 6)   # air, CSF, tumor -> FMF 1 in the reference


def compute_oer(C):
    C = max(C, 0.0); return (OER_MAX*C+K_OER)/(C+K_OER)


def compute_fmf(C_steady, C_depleted):
    oer_s = compute_oer(C_steady); oer_d = compute_oer(C_depleted)
    if oer_s < 1.001: return 1.0
    return max(0.0, min(1.0, oer_d/oer_s))


def solve_flash_1d(pO2_cap_mmHg, cap_half_spacing_um, met_rate, dose_rate, dose_Gy, n_radial=50):
    if cap_half_spacing_um <= 0 or pO2_cap_mmHg <= 0: return (0.0, 0.0)
    C_cap = pO2_cap_mmHg*ALPHA; R = cap_half_spacing_um*1e-4; D = D_O2; m = met_rate; g = G_RAD
    dr = R/n_radial; r = np.linspace(dr/2, R, n_radial); dt_stable = 0.3*dr**2/D
    C = np.full(n_radial, C_cap, dtype=np.float64)
    for it in range(10000):
        C_old = C.copy(); C_new = C.copy()
        for i in range(1, n_radial-1):
            d2 = (C[i+1]-2*C[i]+C[i-1])/dr**2; d1 = (C[i+1]-C[i-1])/(2*dr*r[i])
            metabolism = m*C[i]/(C[i]+K_M) if C[i] > 0 else 0.0
            C_new[i] = C[i]+dt_stable*(D*(d2+d1)-metabolism)
        C_new[0] = C_cap; C_new[-1] = C_new[-2]; C = np.maximum(C_new, 0.0)
        if it > 200 and np.max(np.abs(C-C_old)) < 1e-5: break
    C_steady = C.copy(); weights = r*dr; w_sum = np.sum(weights)
    C_avg_steady = float(np.sum(C_steady*weights)/w_sum)
    if dose_Gy <= 0 or dose_rate <= 0: return (C_avg_steady, C_avg_steady)
    pulse = dose_Gy/dose_rate; dt_flash = min(dt_stable, pulse/200)
    if dt_flash <= 0: return (C_avg_steady, C_avg_steady)
    n_steps = max(int(np.ceil(pulse/dt_flash)), 50); dt_flash = pulse/n_steps
    C_irr = C_steady.copy()
    for step in range(n_steps):
        C_new = C_irr.copy()
        for i in range(1, n_radial-1):
            d2 = (C_irr[i+1]-2*C_irr[i]+C_irr[i-1])/dr**2; d1 = (C_irr[i+1]-C_irr[i-1])/(2*dr*r[i])
            metabolism = m*C_irr[i]/(C_irr[i]+K_M) if C_irr[i] > 0 else 0.0
            C_new[i] = C_irr[i]+dt_flash*(D*(d2+d1)-metabolism-g*dose_rate)
        C_new[0] = C_cap; C_new[-1] = C_new[-2]; C_irr = np.maximum(C_new, 0.0)
    return (C_avg_steady, float(np.sum(C_irr*weights)/w_sum))


def generate_fmf_map(dose_gy, tissue_map, dose_rate, dose_threshold=0.5):
    """Exactly the paper's reference generator (per class, 0.5 Gy dose bins)."""
    fmf_map = np.ones(dose_gy.shape, dtype=np.float32); dose_mask = dose_gy >= dose_threshold
    if not dose_mask.any(): return fmf_map
    for tc in np.unique(tissue_map):
        tc = int(tc)
        if tc not in TISSUE_PHYSIOLOGY: continue
        pO2_cap, cap_sp, met = TISSUE_PHYSIOLOGY[tc]
        if tc in SKIP_CLASSES or cap_sp <= 0 or pO2_cap <= 0: continue
        voxel_mask = (tissue_map == tc) & dose_mask
        if not voxel_mask.any(): continue
        doses = dose_gy[voxel_mask]
        d_min, d_max = max(dose_threshold, doses.min()), doses.max()
        dose_bins = np.arange(d_min, d_max+0.5, 0.5)
        if len(dose_bins) < 2: dose_bins = np.array([d_min, d_max+0.01])
        digitized = np.clip(np.digitize(doses, dose_bins)-1, 0, len(dose_bins)-1)
        lut = {}
        for bi in np.unique(digitized):
            C_ss, C_dep = solve_flash_1d(pO2_cap, cap_sp/2, met, dose_rate, dose_bins[min(int(bi), len(dose_bins)-1)])
            lut[int(bi)] = compute_fmf(C_ss, C_dep)
        fmf_map[voxel_mask] = np.array([lut.get(int(b), 1.0) for b in digitized], dtype=np.float32)
    return fmf_map


# ------------------------------------------------------------------ (2) lookup table
DOSE_GRID = np.arange(0.5, 12.0+1e-9, 0.5)          # covers every dose level used


def build_lookup_table(rates):
    tab = {}
    for rate in rates:
        for tc, (pO2, sp, met) in TISSUE_PHYSIOLOGY.items():
            if tc in SKIP_CLASSES or sp <= 0 or pO2 <= 0: continue
            tab[(tc, rate)] = np.array([compute_fmf(*solve_flash_1d(pO2, sp/2, met, rate, d)) for d in DOSE_GRID],
                                       dtype=np.float64)
    return tab


def lookup_fmf(dose_gy, tissue_map, rate, tab, dose_threshold=0.5):
    fmf = np.ones(dose_gy.shape, dtype=np.float32); dm = dose_gy >= dose_threshold
    for tc in np.unique(tissue_map):
        key = (int(tc), rate)
        if key not in tab: continue
        msk = (tissue_map == tc) & dm
        if msk.any(): fmf[msk] = np.interp(dose_gy[msk], DOSE_GRID, tab[key]).astype(np.float32)
    return fmf


# ------------------------------------------------------------------ (3) closed form Eqs (3)-(6)
def closed_form_fmf(dose_gy, tissue_map, dose_threshold=0.5):
    fmf = np.ones(dose_gy.shape, dtype=np.float32); dm = dose_gy >= dose_threshold
    oer = lambda C: (OER_MAX*np.maximum(C, 0)+K_OER)/(np.maximum(C, 0)+K_OER)
    for tc, (pO2, sp, met) in TISSUE_PHYSIOLOGY.items():
        if tc in SKIP_CLASSES or sp <= 0 or pO2 <= 0: continue
        msk = (tissue_map == tc) & dm
        if not msk.any(): continue
        R = (sp/2)*1e-4
        C_ss = max(pO2*ALPHA-met*R*R/(8*D_O2), 0.0)
        C_dep = np.maximum(C_ss-0.75*G_RAD*dose_gy[msk], 0.0)
        fmf[msk] = np.clip(oer(C_dep)/oer(np.array(C_ss)), 0, 1).astype(np.float32)
    return fmf


# ------------------------------------------------------------------ (4) networks (as in the paper's inference script)
PO2_RANGE = (0.0, 60.0); CAP_SPACING_RANGE = (50.0, 600.0); MET_RATE_RANGE = (0.5, 30.0)
class FiLMLayer(nn.Module):
    def __init__(s, n, c): super().__init__(); s.fc = nn.Linear(n, c*2)
    def forward(s, x, v):
        g, b = s.fc(v).chunk(2, 1); return x*(1+g[..., None, None, None])+b[..., None, None, None]
class ResBlock3D(nn.Module):
    def __init__(s, ch):
        super().__init__()
        s.c1 = nn.Conv3d(ch, ch, 3, padding=1); s.n1 = nn.InstanceNorm3d(ch)
        s.c2 = nn.Conv3d(ch, ch, 3, padding=1); s.n2 = nn.InstanceNorm3d(ch)
        s.film = FiLMLayer(2, ch); s.act = nn.LeakyReLU(0.2, True)
    def forward(s, x, v):
        r = x; o = s.act(s.n1(s.c1(x))); o = s.n2(s.c2(o)); o = s.film(o, v); return s.act(o+r)
class UNetBackbone(nn.Module):
    def __init__(s, in_ch=3, f=32):
        super().__init__()
        s.enc1 = nn.Sequential(nn.Conv3d(in_ch, f, 3, padding=1), nn.InstanceNorm3d(f), nn.LeakyReLU(0.2, True))
        s.res1 = ResBlock3D(f); s.down1 = nn.Conv3d(f, f*2, 2, 2)
        s.enc2 = nn.Sequential(nn.Conv3d(f*2, f*2, 3, padding=1), nn.InstanceNorm3d(f*2), nn.LeakyReLU(0.2, True))
        s.res2 = ResBlock3D(f*2); s.down2 = nn.Conv3d(f*2, f*4, 2, 2)
        s.enc3 = nn.Sequential(nn.Conv3d(f*4, f*4, 3, padding=1), nn.InstanceNorm3d(f*4), nn.LeakyReLU(0.2, True))
        s.res3 = ResBlock3D(f*4); s.down3 = nn.Conv3d(f*4, f*8, 2, 2)
        s.bottleneck = ResBlock3D(f*8)
        s.up3 = nn.ConvTranspose3d(f*8, f*4, 2, 2); s.dec3 = ResBlock3D(f*4)
        s.up2 = nn.ConvTranspose3d(f*4, f*2, 2, 2); s.dec2 = ResBlock3D(f*2)
        s.up1 = nn.ConvTranspose3d(f*2, f, 2, 2); s.dec1 = ResBlock3D(f)
    def forward(s, x, v):
        e1 = s.res1(s.enc1(x), v); d1 = s.down1(e1)
        e2 = s.res2(s.enc2(d1), v); d2 = s.down2(e2)
        e3 = s.res3(s.enc3(d2), v); d3 = s.down3(e3)
        b = s.bottleneck(d3, v)
        u3 = s.up3(b)
        if u3.shape != e3.shape: u3 = F.pad(u3, [0, e3.shape[4]-u3.shape[4], 0, e3.shape[3]-u3.shape[3], 0, e3.shape[2]-u3.shape[2]])
        u3 = s.dec3(u3+e3, v); u2 = s.up2(u3)
        if u2.shape != e2.shape: u2 = F.pad(u2, [0, e2.shape[4]-u2.shape[4], 0, e2.shape[3]-u2.shape[3], 0, e2.shape[2]-u2.shape[2]])
        u2 = s.dec2(u2+e2, v); u1 = s.up1(u2)
        if u1.shape != e1.shape: u1 = F.pad(u1, [0, e1.shape[4]-u1.shape[4], 0, e1.shape[3]-u1.shape[3], 0, e1.shape[2]-u1.shape[2]])
        return s.dec1(u1+e1, v)
class FlashPhysics(nn.Module):
    def __init__(s):
        super().__init__()
        for n, v in [("alpha", 1.3), ("D_O2", 2e-5), ("G_RAD", 0.5), ("OER_MAX", 3.0), ("K_OER", 3.9)]:
            s.register_buffer(n, torch.tensor(v))
    def oer(s, C): C = torch.clamp(C, min=0.); return (s.OER_MAX*C+s.K_OER)/(C+s.K_OER+1e-8)
    def forward(s, pO2, cap, met, dose):
        C_cap = pO2*s.alpha; R = cap*0.5*1e-4
        C_ss = torch.clamp(C_cap-met*R.pow(2)/(8*s.D_O2), min=0.)
        C_dep = torch.clamp(C_ss-0.75*s.G_RAD*dose, min=0.)
        return torch.clamp(s.oer(C_dep)/(s.oer(C_ss)+1e-8), 0., 1.)
class PhysicsFLASHNet(nn.Module):
    def __init__(s, f=32):
        super().__init__(); s.backbone = UNetBackbone(3, f)
        s.head_pO2 = nn.Conv3d(f, 1, 1); s.head_cap = nn.Conv3d(f, 1, 1); s.head_met = nn.Conv3d(f, 1, 1)
        s.physics = FlashPhysics()
    def forward(s, x, film, dl):
        ft = s.backbone(x, film)
        pO2 = torch.sigmoid(s.head_pO2(ft))*(PO2_RANGE[1]-PO2_RANGE[0])+PO2_RANGE[0]
        cap = torch.sigmoid(s.head_cap(ft))*(CAP_SPACING_RANGE[1]-CAP_SPACING_RANGE[0])+CAP_SPACING_RANGE[0]
        met = torch.sigmoid(s.head_met(ft))*(MET_RATE_RANGE[1]-MET_RATE_RANGE[0])+MET_RATE_RANGE[0]
        return s.physics(pO2, cap, met, dl.view(-1, 1, 1, 1, 1)), pO2
class BlackBoxFLASHNet(nn.Module):
    def __init__(s, f=32):
        super().__init__(); s.backbone = UNetBackbone(3, f); s.head_fmf = nn.Conv3d(f, 1, 1)
    def forward(s, x, film): return torch.sigmoid(s.head_fmf(s.backbone(x, film)))*0.5+0.5


def load_ckpt(model, path):
    st = torch.load(path, map_location=DEVICE); rm = {}
    for k, v in st.items():
        nk = k
        if nk.startswith("encoder.head_"): nk = nk[len("encoder."):]
        elif nk.startswith("encoder."): nk = "backbone."+nk[len("encoder."):]
        rm[nk.replace(".conv1.", ".c1.").replace(".conv2.", ".c2.")] = v
    missing, unexpected = model.load_state_dict(rm, strict=False)
    if missing: print(f"  !! {os.path.basename(path)}: {len(missing)} missing keys, e.g. {missing[:3]}")
    model.eval(); return model


def pad16(a, cval=0):
    pads = [(0, (16-s % 16) % 16) for s in a.shape]
    return np.pad(a, pads, constant_values=cval)


def load_inputs(pid, dose_level, cfg):
    proc = np.load(os.path.join(PROCESSED_DIR, f"{pid}.npz"), allow_pickle=True)
    fmf = np.load(os.path.join(FMF_DIR, f"{pid}_fmf.npz"), allow_pickle=True)
    ct = proc["ct"].astype(np.float32); tissue = proc["tissue_map"].astype(np.int64)
    dose_scaled = fmf["dose_normalized"].astype(np.float32)*dose_level
    return ct, tissue, dose_scaled, fmf[cfg].astype(np.float32)


def net_inputs(ct, tissue, dose_scaled, dose_level, dose_rate):
    ct_norm = np.clip((ct+1024.)/4095., 0, 1); dmax = dose_scaled.max()
    dose_01 = dose_scaled/dmax if dmax > 0 else dose_scaled
    inp = np.stack([pad16(ct_norm), pad16(dose_01), pad16(tissue.astype(np.float32)/11.)], 0)[None]
    film = np.array([[dose_level/15., dose_rate/500.]], dtype=np.float32)
    return torch.from_numpy(inp), torch.from_numpy(film)


def sync():
    if DEVICE.type == "cuda": torch.cuda.synchronize()


def mae(pred, gt, valid): return float(np.abs(pred-gt)[valid].mean())


@torch.no_grad()
def main():
    cfg, dl, dr = CONFIG
    hw = {"gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else "none",
          "cpu": next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if "model name" in l), platform.processor()),
          "cpu_threads": os.cpu_count(), "python": platform.python_version(),
          "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__}
    print("hardware/software:", json.dumps(hw, indent=1))
    split = np.load(SPLIT_PATH, allow_pickle=True).item(); test_ids = list(split["test"])
    pts = []
    for pid in test_ids:
        try:
            ct, tis, dose, gt = load_inputs(pid, dl, cfg)
        except Exception as e:
            print(f"  skip {pid}: {e}"); continue
        valid = (dose > 0.5) & (tis != 0)
        if valid.sum() >= 50: pts.append(pid)
    pts = pts[:N_PATIENTS]
    print(f"\n{len(pts)} evaluable test patients, configuration {cfg}\n")
    res = {"hardware": hw, "config": cfg, "patients": pts}

    # ---- (1) reference PDE solver, measured
    print("(1) reference PDE solver (exact paper generator) ...", flush=True)
    t_solver, err_solver = [], []
    for pid in pts[:N_SOLVER]:
        ct, tis, dose, gt = load_inputs(pid, dl, cfg)
        t0 = time.perf_counter(); f = generate_fmf_map(dose, tis, dr); t = time.perf_counter()-t0
        t_solver.append(t); valid = (dose > 0.5) & (tis != 0)
        err_solver.append(float(np.abs(f-gt)[valid].max()))
        print(f"    {pid}: {t:.1f} s   (max |regenerated - stored reference| = {err_solver[-1]:.2e})", flush=True)
    res["solver_s_per_config"] = {"mean": float(np.mean(t_solver)), "values": t_solver,
                                  "max_abs_diff_to_stored_reference": err_solver}
    if SOLVER_ALL16:
        pid = pts[0]; ct, tis, dose1, _ = load_inputs(pid, 1.0, cfg)
        t0 = time.perf_counter()
        for lev in DOSE_LEVELS:
            for rate in DOSE_RATES: generate_fmf_map(dose1*lev, tis, rate)
        t16 = time.perf_counter()-t0
        res["solver_s_all16_one_patient"] = t16
        print(f"    all 16 configurations, {pid}: {t16:.1f} s", flush=True)

    # ---- (2) lookup table
    print("\n(2) lookup table ...", flush=True)
    t0 = time.perf_counter(); tab = build_lookup_table(DOSE_RATES); t_build = time.perf_counter()-t0
    print(f"    one-off precompute ({len(tab)} class/rate curves x {len(DOSE_GRID)} doses): {t_build:.1f} s", flush=True)
    t_lut, e_lut = [], []
    for pid in pts:
        ct, tis, dose, gt = load_inputs(pid, dl, cfg); valid = (dose > 0.5) & (tis != 0)
        t0 = time.perf_counter(); f = lookup_fmf(dose, tis, dr, tab); t_lut.append(time.perf_counter()-t0)
        e_lut.append(mae(f, gt, valid))
    res["lookup"] = {"precompute_s_all_rates": t_build, "eval_s_per_patient": float(np.mean(t_lut)),
                     "mae_mean": float(np.mean(e_lut)), "mae_per_patient": e_lut}

    # ---- (3) closed form Eqs (3)-(6)
    print("(3) closed-form Eqs (3)-(6) ...", flush=True)
    t_cf, e_cf = [], []
    for pid in pts:
        ct, tis, dose, gt = load_inputs(pid, dl, cfg); valid = (dose > 0.5) & (tis != 0)
        t0 = time.perf_counter(); f = closed_form_fmf(dose, tis); t_cf.append(time.perf_counter()-t0)
        e_cf.append(mae(f, gt, valid))
    res["closed_form"] = {"eval_s_per_patient": float(np.mean(t_cf)), "mae_mean": float(np.mean(e_cf)),
                          "mae_per_patient": e_cf}

    # ---- (4) networks
    print("(4) networks ...", flush=True)
    A = load_ckpt(BlackBoxFLASHNet(32).to(DEVICE), CKPT_A)
    B = load_ckpt(PhysicsFLASHNet(32).to(DEVICE), CKPT_B)
    tl, tp, tt, ta, tb, eA, eB = [], [], [], [], [], [], []
    for k, pid in enumerate(pts):
        t0 = time.perf_counter(); ct, tis, dose, gt = load_inputs(pid, dl, cfg); tl.append(time.perf_counter()-t0)
        t0 = time.perf_counter(); inp, film = net_inputs(ct, tis, dose, dl, dr); tp.append(time.perf_counter()-t0)
        sync(); t0 = time.perf_counter(); inp = inp.to(DEVICE); film = film.to(DEVICE); sync(); tt.append(time.perf_counter()-t0)
        dlt = film[:, 0]*15.
        for _ in range(3): A(inp, film); B(inp, film, dlt)
        sync(); t0 = time.perf_counter()
        for _ in range(NET_REPEATS): pa = A(inp, film)
        sync(); ta.append((time.perf_counter()-t0)/NET_REPEATS)
        t0 = time.perf_counter()
        for _ in range(NET_REPEATS): pb, _ = B(inp, film, dlt)
        sync(); tb.append((time.perf_counter()-t0)/NET_REPEATS)
        D, H, W = gt.shape; valid = (dose > 0.5) & (tis != 0)
        eA.append(mae(pa[0, 0, :D, :H, :W].float().cpu().numpy(), gt, valid))
        eB.append(mae(pb[0, 0, :D, :H, :W].float().cpu().numpy(), gt, valid))
    res["networks"] = {"load_s": float(np.mean(tl)), "preprocess_s": float(np.mean(tp)), "to_gpu_s": float(np.mean(tt)),
                       "pathA_infer_s": float(np.mean(ta)), "pathB_infer_s": float(np.mean(tb)),
                       "pathA_mae_mean": float(np.mean(eA)), "pathB_mae_mean": float(np.mean(eB)),
                       "pathA_mae_per_patient": eA, "pathB_mae_per_patient": eB}

    json.dump(res, open(os.path.join(SAVE_DIR, "flashnet_timing_benchmark.json"), "w"), indent=2)
    n = res["networks"]; ls = res["lookup"]; cf = res["closed_form"]; s = res["solver_s_per_config"]["mean"]
    print("\n" + "="*84)
    print(f"  {cfg}, {len(pts)} test patients, {hw['gpu']} / {hw['cpu']}")
    print("="*84)
    print(f"  {'method':42s} {'time per patient':>18s} {'FMF MAE':>10s}")
    print(f"  {'PDE solver (reference generator, CPU)':42s} {s:>16.2f} s {'0 (ref.)':>10s}")
    print(f"  {'Lookup table, evaluation (CPU)':42s} {ls['eval_s_per_patient']*1e3:>15.1f} ms {ls['mae_mean']:>10.4f}")
    print(f"  {'   + one-off precompute, all rates':42s} {ls['precompute_s_all_rates']:>16.1f} s")
    print(f"  {'Closed-form Eqs (3)-(6) (CPU)':42s} {cf['eval_s_per_patient']*1e3:>15.1f} ms {cf['mae_mean']:>10.4f}")
    print(f"  {'Path A network, inference (GPU)':42s} {n['pathA_infer_s']*1e3:>15.1f} ms {n['pathA_mae_mean']:>10.4f}")
    print(f"  {'Path B network, inference (GPU)':42s} {n['pathB_infer_s']*1e3:>15.1f} ms {n['pathB_mae_mean']:>10.4f}")
    print(f"  {'   network preprocessing / host-to-GPU':42s} {n['preprocess_s']*1e3:>8.1f} / {n['to_gpu_s']*1e3:.1f} ms")
    print(f"  {'   loading patient files (all methods)':42s} {n['load_s']*1e3:>15.1f} ms")
    if "solver_s_all16_one_patient" in res:
        print(f"  {'PDE solver, all 16 configurations, 1 pt':42s} {res['solver_s_all16_one_patient']:>16.1f} s")
    print("="*84)
    print(f"  saved {os.path.join(SAVE_DIR, 'flashnet_timing_benchmark.json')}")


if __name__ == "__main__":
    main()
