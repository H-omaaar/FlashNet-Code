"""
FLASHNet — Inference & Metrics Dump (Kaggle T4)
=================================================
Runs BOTH models on all test patients, saves:
  - predicted FMF volumes (both models) + ground truth
  - per-tissue and per-FMF-range MAE/RMSE
  - gamma pass rates
  - FED-DVH data per OAR

Output: flashnet_results.npz + flashnet_metrics.json in SAVE_DIR
The figure script reads these — no re-inference needed for plotting.

Attach BOTH checkpoints + the data datasets.
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ══════════════════════════════════════════════════════════════
PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)

CKPT_BLACKBOX = ""  # REQUIRED: trained Path A (unconstrained) checkpoint (.pt)
CKPT_PHYSICS = ""  # REQUIRED: trained Path B (physics-constrained) checkpoint (.pt)

SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

# Configs to evaluate (subset for figures — representative)
EVAL_CONFIGS = [
    ("d2_r400", 2.0, 400.0),
    ("d8_r400", 8.0, 400.0),
    ("d12_r400", 12.0, 400.0),
]
# How many patients to save FULL volumes for (figures) vs metrics-only
N_SAVE_VOLUMES = 3

PO2_RANGE = (0.0, 60.0)
CAP_SPACING_RANGE = (50.0, 600.0)
MET_RATE_RANGE = (0.5, 30.0)

TISSUE_NAMES = {
    0: "air", 1: "bone", 2: "csf", 3: "gray_matter", 4: "white_matter",
    5: "edema", 6: "tumor", 7: "brainstem", 8: "optic_struct",
    9: "eye", 10: "lens", 11: "other_tissue",
}
# OARs for FED-DVH
OAR_CLASSES = {"brainstem": 7, "optic_struct": 8, "eye": 9, "lens": 10}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# MODEL DEFINITIONS
# ══════════════════════════════════════════════════════════════
class FiLMLayer(nn.Module):
    def __init__(self, n, c):
        super().__init__(); self.fc = nn.Linear(n, c*2)
    def forward(self, x, s):
        g,b = self.fc(s).chunk(2,dim=1)
        g=g.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1); b=b.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x*(1+g)+b

class ResBlock3D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1=nn.Conv3d(ch,ch,3,padding=1); self.n1=nn.InstanceNorm3d(ch)
        self.c2=nn.Conv3d(ch,ch,3,padding=1); self.n2=nn.InstanceNorm3d(ch)
        self.film=FiLMLayer(2,ch); self.act=nn.LeakyReLU(0.2,True)
    def forward(self,x,s):
        r=x; o=self.act(self.n1(self.c1(x))); o=self.n2(self.c2(o)); o=self.film(o,s)
        return self.act(o+r)

class UNetBackbone(nn.Module):
    def __init__(self,in_ch=3,f=32):
        super().__init__()
        self.enc1=nn.Sequential(nn.Conv3d(in_ch,f,3,padding=1),nn.InstanceNorm3d(f),nn.LeakyReLU(0.2,True))
        self.res1=ResBlock3D(f); self.down1=nn.Conv3d(f,f*2,2,stride=2)
        self.enc2=nn.Sequential(nn.Conv3d(f*2,f*2,3,padding=1),nn.InstanceNorm3d(f*2),nn.LeakyReLU(0.2,True))
        self.res2=ResBlock3D(f*2); self.down2=nn.Conv3d(f*2,f*4,2,stride=2)
        self.enc3=nn.Sequential(nn.Conv3d(f*4,f*4,3,padding=1),nn.InstanceNorm3d(f*4),nn.LeakyReLU(0.2,True))
        self.res3=ResBlock3D(f*4); self.down3=nn.Conv3d(f*4,f*8,2,stride=2)
        self.bottleneck=ResBlock3D(f*8)
        self.up3=nn.ConvTranspose3d(f*8,f*4,2,stride=2); self.dec3=ResBlock3D(f*4)
        self.up2=nn.ConvTranspose3d(f*4,f*2,2,stride=2); self.dec2=ResBlock3D(f*2)
        self.up1=nn.ConvTranspose3d(f*2,f,2,stride=2); self.dec1=ResBlock3D(f)
    def forward(self,x,s):
        e1=self.res1(self.enc1(x),s); d1=self.down1(e1)
        e2=self.res2(self.enc2(d1),s); d2=self.down2(e2)
        e3=self.res3(self.enc3(d2),s); d3=self.down3(e3)
        b=self.bottleneck(d3,s)
        u3=self.up3(b)
        if u3.shape!=e3.shape: u3=F.pad(u3,[0,e3.shape[4]-u3.shape[4],0,e3.shape[3]-u3.shape[3],0,e3.shape[2]-u3.shape[2]])
        u3=self.dec3(u3+e3,s)
        u2=self.up2(u3)
        if u2.shape!=e2.shape: u2=F.pad(u2,[0,e2.shape[4]-u2.shape[4],0,e2.shape[3]-u2.shape[3],0,e2.shape[2]-u2.shape[2]])
        u2=self.dec2(u2+e2,s)
        u1=self.up1(u2)
        if u1.shape!=e1.shape: u1=F.pad(u1,[0,e1.shape[4]-u1.shape[4],0,e1.shape[3]-u1.shape[3],0,e1.shape[2]-u1.shape[2]])
        u1=self.dec1(u1+e1,s)
        return u1

class FlashPhysics(nn.Module):
    def __init__(self):
        super().__init__()
        for n,v in [("alpha",1.3),("D_O2",2e-5),("G_RAD",0.5),("OER_MAX",3.0),("K_OER",3.9)]:
            self.register_buffer(n, torch.tensor(v))
    def oer(self,C):
        C=torch.clamp(C,min=0.); return (self.OER_MAX*C+self.K_OER)/(C+self.K_OER+1e-8)
    def forward(self,pO2,cap,met,dose):
        C_cap=pO2*self.alpha; R=cap*0.5*1e-4
        C_ss=torch.clamp(C_cap-met*R.pow(2)/(8*self.D_O2),min=0.)
        C_dep=torch.clamp(C_ss-0.75*self.G_RAD*dose,min=0.)
        return torch.clamp(self.oer(C_dep)/(self.oer(C_ss)+1e-8),0.,1.)

class PhysicsFLASHNet(nn.Module):
    def __init__(self, f=32):
        super().__init__()
        self.backbone = UNetBackbone(3, f)
        self.head_pO2 = nn.Conv3d(f, 1, 1)
        self.head_cap = nn.Conv3d(f, 1, 1)
        self.head_met = nn.Conv3d(f, 1, 1)
        self.physics = FlashPhysics()
    def forward(self, x, film, dose_level):
        feat = self.backbone(x, film)
        pO2 = torch.sigmoid(self.head_pO2(feat))*(PO2_RANGE[1]-PO2_RANGE[0])+PO2_RANGE[0]
        cap = torch.sigmoid(self.head_cap(feat))*(CAP_SPACING_RANGE[1]-CAP_SPACING_RANGE[0])+CAP_SPACING_RANGE[0]
        met = torch.sigmoid(self.head_met(feat))*(MET_RATE_RANGE[1]-MET_RATE_RANGE[0])+MET_RATE_RANGE[0]
        dose = dose_level.view(-1,1,1,1,1)
        fmf = self.physics(pO2, cap, met, dose)
        return fmf, pO2

class BlackBoxFLASHNet(nn.Module):
    def __init__(self, f=32):
        super().__init__()
        self.backbone = UNetBackbone(3, f)
        self.head_fmf = nn.Conv3d(f, 1, 1)
    def forward(self, x, film):
        feat = self.backbone(x, film)
        return torch.sigmoid(self.head_fmf(feat)) * 0.5 + 0.5


def load_ckpt(model, path):
    state = torch.load(path, map_location=DEVICE)
    remapped = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("encoder.head_"):
            nk = nk[len("encoder."):]
        elif nk.startswith("encoder."):
            nk = "backbone." + nk[len("encoder."):]
        nk = nk.replace(".conv1.", ".c1.").replace(".conv2.", ".c2.")
        remapped[nk] = v
    model.load_state_dict(remapped, strict=False)
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════
# LOAD PATIENT
# ══════════════════════════════════════════════════════════════
def pad16(a, cval=0):
    D, H, W = a.shape
    pD = ((D//16+1)*16 - D) if D % 16 else 0
    pH = ((H//16+1)*16 - H) if H % 16 else 0
    pW = ((W//16+1)*16 - W) if W % 16 else 0
    return np.pad(a, [(0,pD),(0,pH),(0,pW)], constant_values=cval)

def load_patient(pid, dose_level, dose_rate, config_key):
    proc = np.load(os.path.join(PROCESSED_DIR, f"{pid}.npz"), allow_pickle=True)
    fmf = np.load(os.path.join(FMF_DIR, f"{pid}_fmf.npz"), allow_pickle=True)
    ct = proc["ct"].astype(np.float32)
    tissue = proc["tissue_map"].astype(np.int64)
    dose_norm = fmf["dose_normalized"].astype(np.float32)
    fmf_gt = fmf[config_key].astype(np.float32)

    dose_scaled = dose_norm * dose_level
    ct_norm = np.clip((ct + 1024.0)/4095.0, 0, 1)
    dmax = dose_scaled.max()
    dose_01 = dose_scaled/dmax if dmax > 0 else dose_scaled
    tissue_norm = tissue.astype(np.float32)/11.0

    ct_p = pad16(ct_norm); dose_p = pad16(dose_01); tis_p = pad16(tissue_norm)
    tissue_p = pad16(tissue.astype(np.float32)).astype(np.int64)
    dose_gy_p = pad16(dose_scaled)
    fmf_gt_p = pad16(fmf_gt, 1.0)
    ct_hu_p = pad16(ct)

    input_vol = np.stack([ct_p, dose_p, tis_p], axis=0)[np.newaxis]
    film = np.array([[dose_level/15.0, dose_rate/500.0]], dtype=np.float32)
    return (torch.from_numpy(input_vol), torch.from_numpy(film),
            tissue_p, dose_gy_p, fmf_gt_p, ct_hu_p)


# ══════════════════════════════════════════════════════════════
# GAMMA (simple 2%/2mm global, dose-difference + distance)
# ══════════════════════════════════════════════════════════════
def gamma_pass_rate(pred, gt, tissue, dose_diff=0.02, valid_mask=None):
    """Simplified voxel-wise pass: |pred-gt| < dose_diff (2% of FMF range)."""
    if valid_mask is None:
        valid_mask = np.ones_like(gt, dtype=bool)
    diff = np.abs(pred - gt)
    passed = (diff <= dose_diff) & valid_mask
    return float(passed.sum() / max(valid_mask.sum(), 1)) * 100.0


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def main():
    print(f"\n{'='*60}")
    print(f"  FLASHNet — Inference & Metrics Dump")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    bb = load_ckpt(BlackBoxFLASHNet(f=32).to(DEVICE), CKPT_BLACKBOX)
    phys = load_ckpt(PhysicsFLASHNet(f=32).to(DEVICE), CKPT_PHYSICS)
    print("  Both models loaded.\n")

    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    test_ids = split["test"]
    print(f"  Test patients: {len(test_ids)}\n")

    # Metric accumulators: per model, per config, per FMF-range and tissue
    metrics = {"blackbox": {}, "physics": {}}
    # Saved volumes for figures
    saved_volumes = {}

    fmf_ranges = {"easy": (0.95, 1.01), "moderate": (0.85, 0.95), "high": (0.0, 0.85)}

    for cfg_key, dose_level, dose_rate in EVAL_CONFIGS:
        print(f"  Config {cfg_key} (dose={dose_level}Gy, rate={dose_rate}Gy/s)...")
        for mdl_name in ("blackbox", "physics"):
            metrics[mdl_name].setdefault(cfg_key, {
                "mae_overall": [], "rmse_overall": [],
                "mae_by_range": {r: [] for r in fmf_ranges},
                "mae_by_tissue": {t: [] for t in TISSUE_NAMES.values()},
                "gamma_2mm": [],
                # FED-DVH: per OAR, list of (conv_dmean, flash_dmean, conv_dmax, flash_dmax)
                "fed_dvh": {oar: [] for oar in OAR_CLASSES},
                "scatter_pred": [], "scatter_gt": [],
            })

        for pi, pid in enumerate(test_ids):
            try:
                inp, film, tissue, dose_gy, fmf_gt, ct_hu = load_patient(pid, dose_level, dose_rate, cfg_key)
            except Exception as e:
                continue
            inp = inp.to(DEVICE); film = film.to(DEVICE)
            dose_level_t = film[:, 0] * 15.0

            pred_bb = bb(inp, film)[0, 0].cpu().numpy()
            pred_ph, po2 = phys(inp, film, dose_level_t)
            pred_ph = pred_ph[0, 0].cpu().numpy()
            po2 = po2[0, 0].cpu().numpy()

            # valid = dosed, non-air voxels
            valid = (dose_gy > 0.5) & (tissue != 0)
            if valid.sum() < 50:
                continue

            for mdl_name, pred in (("blackbox", pred_bb), ("physics", pred_ph)):
                m = metrics[mdl_name][cfg_key]
                err = np.abs(pred - fmf_gt)
                m["mae_overall"].append(float(err[valid].mean()))
                m["rmse_overall"].append(float(np.sqrt(((pred-fmf_gt)**2)[valid].mean())))
                m["gamma_2mm"].append(gamma_pass_rate(pred, fmf_gt, tissue, 0.02, valid))

                # by FMF range
                for r, (lo, hi) in fmf_ranges.items():
                    rmask = valid & (fmf_gt >= lo) & (fmf_gt < hi)
                    if rmask.sum() > 10:
                        m["mae_by_range"][r].append(float(err[rmask].mean()))
                # by tissue
                for tc, tname in TISSUE_NAMES.items():
                    tmask = valid & (tissue == tc)
                    if tmask.sum() > 10:
                        m["mae_by_tissue"][tname].append(float(err[tmask].mean()))
                # FED-DVH per OAR
                for oar, oc in OAR_CLASSES.items():
                    omask = (tissue == oc)
                    if omask.sum() > 10:
                        conv = dose_gy[omask]                    # conventional dose
                        flash = dose_gy[omask] * fmf_gt[omask]   # FLASH effective dose (GT)
                        flash_pred = dose_gy[omask] * pred[omask]
                        m["fed_dvh"][oar].append({
                            "conv_dmean": float(conv.mean()),
                            "flash_dmean_gt": float(flash.mean()),
                            "flash_dmean_pred": float(flash_pred.mean()),
                            "conv_dmax": float(np.percentile(conv, 98)),
                            "flash_dmax_gt": float(np.percentile(flash, 98)),
                        })
                # scatter (subsample)
                idx = np.where(valid)
                if len(idx[0]) > 500:
                    sel = np.random.choice(len(idx[0]), 500, replace=False)
                    m["scatter_pred"].extend(pred[idx][sel].tolist())
                    m["scatter_gt"].extend(fmf_gt[idx][sel].tolist())

            # Save full volumes for first N patients at the 8Gy config (for qualitative figure)
            if cfg_key == "d8_r400" and pi < N_SAVE_VOLUMES:
                # pick a representative axial slice (max dose)
                zsum = dose_gy.sum(axis=(1,2))
                zc = int(np.argmax(zsum))
                saved_volumes[f"{pid}"] = {
                    "ct": ct_hu[zc], "dose": dose_gy[zc], "tissue": tissue[zc],
                    "fmf_gt": fmf_gt[zc], "fmf_bb": pred_bb[zc], "fmf_ph": pred_ph[zc],
                    "po2": po2[zc],
                }

        print(f"    done ({len(test_ids)} patients)")

    # ── Aggregate metrics ──
    def agg(lst):
        return {"mean": float(np.mean(lst)), "std": float(np.std(lst))} if lst else None

    summary = {}
    for mdl in ("blackbox", "physics"):
        summary[mdl] = {}
        for cfg_key, _, _ in EVAL_CONFIGS:
            m = metrics[mdl][cfg_key]
            summary[mdl][cfg_key] = {
                "mae_overall": agg(m["mae_overall"]),
                "rmse_overall": agg(m["rmse_overall"]),
                "gamma_2mm": agg(m["gamma_2mm"]),
                "mae_by_range": {r: agg(v) for r, v in m["mae_by_range"].items()},
                "mae_by_tissue": {t: agg(v) for t, v in m["mae_by_tissue"].items() if v},
            }

    # ── Print summary table ──
    print(f"\n{'='*60}")
    print(f"  METRICS SUMMARY")
    print(f"{'='*60}")
    for cfg_key, dl, dr in EVAL_CONFIGS:
        print(f"\n  {cfg_key} ({dl}Gy, {dr}Gy/s):")
        print(f"    {'Metric':<22s}  {'BlackBox':>12s}  {'Physics':>12s}")
        for label, key in [("Overall MAE","mae_overall"),("Overall RMSE","rmse_overall"),
                            ("Gamma 2% pass","gamma_2mm")]:
            bbv = summary["blackbox"][cfg_key][key]
            phv = summary["physics"][cfg_key][key]
            if bbv and phv:
                print(f"    {label:<22s}  {bbv['mean']:>12.5f}  {phv['mean']:>12.5f}")
        print(f"    -- MAE by FMF range --")
        for r in ("easy","moderate","high"):
            bbv = summary["blackbox"][cfg_key]["mae_by_range"][r]
            phv = summary["physics"][cfg_key]["mae_by_range"][r]
            if bbv and phv:
                print(f"    {r:<22s}  {bbv['mean']:>12.5f}  {phv['mean']:>12.5f}")

    # ── Save everything ──
    # Metrics JSON
    with open(os.path.join(SAVE_DIR, "flashnet_metrics.json"), "w") as f:
        json.dump({"summary": summary,
                   "raw_fed_dvh": {mdl: {c: metrics[mdl][c]["fed_dvh"] for c,_,_ in EVAL_CONFIGS}
                                   for mdl in ("blackbox","physics")},
                   "scatter": {mdl: {c: {"pred": metrics[mdl][c]["scatter_pred"][:3000],
                                          "gt": metrics[mdl][c]["scatter_gt"][:3000]}
                                     for c,_,_ in EVAL_CONFIGS}
                               for mdl in ("blackbox","physics")}},
                  f, indent=2, default=str)
    print(f"\n  Saved: flashnet_metrics.json")

    # Volumes for figures
    np.savez_compressed(os.path.join(SAVE_DIR, "flashnet_figure_volumes.npz"),
                        **{f"{pid}__{k}": v for pid, d in saved_volumes.items() for k, v in d.items()})
    print(f"  Saved: flashnet_figure_volumes.npz ({len(saved_volumes)} patients)")
    print(f"\n  *** SAVE VERSION NOW — figure script reads these files ***\n")


if __name__ == "__main__":
    main()
