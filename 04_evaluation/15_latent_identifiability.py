"""
FLASHNet — Identifiability of Path B's latent physiology
=========================================================
Loads the trained physics-constrained network (Path B), runs it on the test
patients and reports, for each tissue class:
  * the predicted pO2_cap, intercapillary spacing and metabolic rate
    (mean over test patients, with SD) next to the values assigned in the
    reference physiology table,
  * the within-tissue spread of each latent map (coefficient of variation),
and, over all irradiated normal-tissue voxels (dose >= 0.5 Gy, excluding air,
CSF and tumor), the Spearman correlations between the three latent maps.

Strong correlations and latent values far from the assigned ones while the
FMF fit stays good indicate that the three parameters are not identifiable
from the FMF target (many combinations give the same FMF).

Output: latent_identifiability.csv and latent_identifiability.json in SAVE_DIR.
Requirements: pip install numpy scipy pandas torch
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats

PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz (02_extract_and_classify.py)
FMF_DIR = ""        # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py)
SPLIT_PATH = ""     # REQUIRED: split.npy with the fixed train/val/test split
CHECKPOINT = ""     # REQUIRED: trained Path B checkpoint (.pt) from 08_train_pathB_physics_constrained.py
SAVE_DIR = "."      # output folder

DOSE_LEVEL = 8.0
DOSE_RATE = 400.0
VOXELS_PER_PATIENT = 20000   # random subsample for the correlation analysis
SEED = 0

PO2_RANGE = (0.0, 60.0)
CAP_SPACING_RANGE = (50.0, 600.0)
MET_RATE_RANGE = (0.5, 30.0)

TISSUE_NAMES = {0: "air", 1: "bone", 2: "csf", 3: "gray_matter", 4: "white_matter", 5: "edema",
                6: "tumor", 7: "brainstem", 8: "optic_struct", 9: "eye", 10: "lens", 11: "other_tissue"}
# COPY the table used in 03_generate_fmf_reference.py:
# class id: (pO2_cap mmHg, FULL intercapillary distance μm, m μM/s)
TISSUE_PHYSIOLOGY = {
    0: (0.0, 0.0, 0.0), 1: (20.0, 300.0, 2.0), 2: (40.0, 0.0, 0.0), 3: (35.0, 200.0, 20.0),
    4: (25.0, 300.0, 10.0), 5: (20.0, 350.0, 8.0), 6: (8.0, 500.0, 25.0), 7: (30.0, 250.0, 15.0),
    8: (30.0, 200.0, 12.0), 9: (25.0, 250.0, 8.0), 10: (5.0, 600.0, 2.0), 11: (30.0, 250.0, 10.0),
}
EXCLUDED = (0, 2, 6)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# MODEL AND DATA (identical to 14_latent_physiology_validation.py)
# ══════════════════════════════════════════════════════════════
class FiLMLayer(nn.Module):
    def __init__(self, n_scalars, n_channels):
        super().__init__()
        self.fc = nn.Linear(n_scalars, n_channels * 2)
    def forward(self, x, s):
        g, b = self.fc(s).chunk(2, dim=1)
        g = g.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        b = b.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x * (1 + g) + b

class ResBlock3D(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.c1 = nn.Conv3d(ch, ch, 3, padding=1); self.n1 = nn.InstanceNorm3d(ch)
        self.c2 = nn.Conv3d(ch, ch, 3, padding=1); self.n2 = nn.InstanceNorm3d(ch)
        self.film = FiLMLayer(2, ch); self.act = nn.LeakyReLU(0.2, True)
    def forward(self, x, s):
        r = x
        o = self.act(self.n1(self.c1(x)))
        o = self.n2(self.c2(o))
        o = self.film(o, s)
        return self.act(o + r)

class UNetBackbone(nn.Module):
    def __init__(self, in_ch=3, f=32):
        super().__init__()
        self.enc1 = nn.Sequential(nn.Conv3d(in_ch, f, 3, padding=1), nn.InstanceNorm3d(f), nn.LeakyReLU(0.2, True))
        self.res1 = ResBlock3D(f); self.down1 = nn.Conv3d(f, f*2, 2, stride=2)
        self.enc2 = nn.Sequential(nn.Conv3d(f*2, f*2, 3, padding=1), nn.InstanceNorm3d(f*2), nn.LeakyReLU(0.2, True))
        self.res2 = ResBlock3D(f*2); self.down2 = nn.Conv3d(f*2, f*4, 2, stride=2)
        self.enc3 = nn.Sequential(nn.Conv3d(f*4, f*4, 3, padding=1), nn.InstanceNorm3d(f*4), nn.LeakyReLU(0.2, True))
        self.res3 = ResBlock3D(f*4); self.down3 = nn.Conv3d(f*4, f*8, 2, stride=2)
        self.bottleneck = ResBlock3D(f*8)
        self.up3 = nn.ConvTranspose3d(f*8, f*4, 2, stride=2); self.dec3 = ResBlock3D(f*4)
        self.up2 = nn.ConvTranspose3d(f*4, f*2, 2, stride=2); self.dec2 = ResBlock3D(f*2)
        self.up1 = nn.ConvTranspose3d(f*2, f, 2, stride=2); self.dec1 = ResBlock3D(f)
    def forward(self, x, s):
        e1 = self.res1(self.enc1(x), s); d1 = self.down1(e1)
        e2 = self.res2(self.enc2(d1), s); d2 = self.down2(e2)
        e3 = self.res3(self.enc3(d2), s); d3 = self.down3(e3)
        b = self.bottleneck(d3, s)
        u3 = self.up3(b)
        if u3.shape != e3.shape: u3 = F.pad(u3, [0,e3.shape[4]-u3.shape[4],0,e3.shape[3]-u3.shape[3],0,e3.shape[2]-u3.shape[2]])
        u3 = self.dec3(u3+e3, s)
        u2 = self.up2(u3)
        if u2.shape != e2.shape: u2 = F.pad(u2, [0,e2.shape[4]-u2.shape[4],0,e2.shape[3]-u2.shape[3],0,e2.shape[2]-u2.shape[2]])
        u2 = self.dec2(u2+e2, s)
        u1 = self.up1(u2)
        if u1.shape != e1.shape: u1 = F.pad(u1, [0,e1.shape[4]-u1.shape[4],0,e1.shape[3]-u1.shape[3],0,e1.shape[2]-u1.shape[2]])
        u1 = self.dec1(u1+e1, s)
        return u1

class FlashPhysics(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("alpha", torch.tensor(1.3))
        self.register_buffer("D_O2", torch.tensor(2.0e-5))
        self.register_buffer("G_RAD", torch.tensor(0.5))
        self.register_buffer("OER_MAX", torch.tensor(3.0))
        self.register_buffer("K_OER", torch.tensor(3.9))
    def oer(self, C):
        C = torch.clamp(C, min=0.0)
        return (self.OER_MAX*C + self.K_OER) / (C + self.K_OER + 1e-8)
    def forward(self, pO2, cap, met, dose):
        C_cap = pO2 * self.alpha
        R = cap * 0.5 * 1e-4
        C_ss = torch.clamp(C_cap - met*R.pow(2)/(8.0*self.D_O2), min=0.0)
        C_dep = torch.clamp(C_ss - 0.75*self.G_RAD*dose, min=0.0)
        return torch.clamp(self.oer(C_dep)/(self.oer(C_ss)+1e-8), 0.0, 1.0)

class FLASHNet(nn.Module):
    def __init__(self, f=32):
        super().__init__()
        self.backbone = UNetBackbone(3, f)
        self.head_pO2 = nn.Conv3d(f, 1, 1)
        self.head_cap = nn.Conv3d(f, 1, 1)
        self.head_met = nn.Conv3d(f, 1, 1)
        self.physics = FlashPhysics()
    def forward(self, x, film, dose_level, return_latent=True):
        feat = self.backbone(x, film)
        pO2 = torch.sigmoid(self.head_pO2(feat))*(PO2_RANGE[1]-PO2_RANGE[0])+PO2_RANGE[0]
        cap = torch.sigmoid(self.head_cap(feat))*(CAP_SPACING_RANGE[1]-CAP_SPACING_RANGE[0])+CAP_SPACING_RANGE[0]
        met = torch.sigmoid(self.head_met(feat))*(MET_RATE_RANGE[1]-MET_RATE_RANGE[0])+MET_RATE_RANGE[0]
        dose = dose_level.view(-1, 1, 1, 1, 1)
        fmf = self.physics(pO2, cap, met, dose)
        if return_latent:
            return fmf, {"pO2": pO2, "cap": cap, "met": met}
        return fmf


# ══════════════════════════════════════════════════════════════
# LOAD PATIENT (full volume, padded to divisible by 16)
# ══════════════════════════════════════════════════════════════
def load_patient_volume(pid, dose_level=8.0, dose_rate=200.0):
    proc = np.load(os.path.join(PROCESSED_DIR, f"{pid}.npz"), allow_pickle=True)
    fmf = np.load(os.path.join(FMF_DIR, f"{pid}_fmf.npz"), allow_pickle=True)

    ct = proc["ct"].astype(np.float32)
    tissue = proc["tissue_map"].astype(np.int64)
    dose_norm = fmf["dose_normalized"].astype(np.float32)

    dose_scaled = dose_norm * dose_level
    ct_norm = np.clip((ct + 1024.0) / 4095.0, 0, 1)
    dose_max = dose_scaled.max()
    dose_01 = dose_scaled / dose_max if dose_max > 0 else dose_scaled
    tissue_norm = tissue.astype(np.float32) / 11.0

    # Pad to divisible by 16
    def pad16(a, cval=0):
        D, H, W = a.shape
        pD = ((D // 16 + 1) * 16 - D) if D % 16 else 0
        pH = ((H // 16 + 1) * 16 - H) if H % 16 else 0
        pW = ((W // 16 + 1) * 16 - W) if W % 16 else 0
        return np.pad(a, [(0, pD), (0, pH), (0, pW)], constant_values=cval)

    ct_p = pad16(ct_norm)
    dose_p = pad16(dose_01)
    tis_p = pad16(tissue_norm)
    tissue_orig = pad16(tissue.astype(np.float32)).astype(np.int64)

    input_vol = np.stack([ct_p, dose_p, tis_p], axis=0)[np.newaxis]  # (1,3,D,H,W)
    film = np.array([[dose_level/15.0, dose_rate/500.0]], dtype=np.float32)

    return (torch.from_numpy(input_vol), torch.from_numpy(film),
            tissue_orig, dose_scaled.max())



# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def main():
    rng = np.random.default_rng(SEED)
    model = FLASHNet(f=32).to(DEVICE)
    state = torch.load(CHECKPOINT, map_location=DEVICE)

    # ── Remap trained checkpoint keys to this model's naming ──
    # Handles BOTH:
    #   old main model:  encoder.* / conv1,conv2  (heads inside encoder)
    #   Path B model:    backbone.* / c1,c2       (heads at top level) — already matches
    remapped = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("encoder.head_"):
            nk = nk[len("encoder."):]          # encoder.head_pO2.* -> head_pO2.*
        elif nk.startswith("encoder."):
            nk = "backbone." + nk[len("encoder."):]
        nk = nk.replace(".conv1.", ".c1.").replace(".conv2.", ".c2.")
        remapped[nk] = v

    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(remapped.keys())
    missing = model_keys - ckpt_keys
    unexpected = ckpt_keys - model_keys

    if missing or unexpected:
        print(f"  Remap check — missing: {len(missing)}, unexpected: {len(unexpected)}")
        if missing:
            print(f"    First missing: {list(missing)[:3]}")
        if unexpected:
            print(f"    First unexpected: {list(unexpected)[:3]}")
        # Only proceed if the CORE weights map (allow physics buffers to differ)
        core_missing = [m for m in missing if not m.startswith("physics.")]
        if core_missing:
            raise RuntimeError(f"Checkpoint remap failed — {len(core_missing)} core keys unmatched. "
                               f"Model will NOT load correctly. Aborting to avoid random-weight results.")

    model.load_state_dict(remapped, strict=False)
    model.eval()

    # Verify load actually took effect (not random weights)
    w = model.backbone.enc1[0].weight
    print(f"  Model loaded. Sanity: enc1 weight mean={w.mean().item():+.5f}, std={w.std().item():.5f}")
    print(f"  (std near 0.0 would mean random init — should be a trained value)\n")

    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    per_tissue = {tc: {"pO2": [], "cap": [], "met": [], "cv_pO2": [], "cv_cap": [], "cv_met": []}
                  for tc in TISSUE_NAMES}
    pooled = {"pO2": [], "cap": [], "met": []}
    for pid in split["test"]:
        try:
            input_vol, film, tissue_orig, _ = load_patient_volume(pid, DOSE_LEVEL, DOSE_RATE)
        except Exception as e:
            print(f"    {pid}: skipped ({e})")
            continue
        input_vol, film = input_vol.to(DEVICE), film.to(DEVICE)
        _, lat = model(input_vol, film, film[:, 0] * 15.0, return_latent=True)
        maps = {k: lat[k][0, 0].cpu().numpy() for k in ("pO2", "cap", "met")}
        dose = input_vol[0, 1].cpu().numpy()          # dose / D_max
        irr = dose * DOSE_LEVEL >= 0.5
        for tc in TISSUE_NAMES:
            mask = (tissue_orig == tc)
            if mask.sum() > 20:
                for k in ("pO2", "cap", "met"):
                    v = maps[k][mask]
                    per_tissue[tc][k].append(float(v.mean()))
                    per_tissue[tc]["cv_" + k].append(float(v.std() / (abs(v.mean()) + 1e-8)))
        sel = np.flatnonzero((irr & ~np.isin(tissue_orig, EXCLUDED)).ravel())
        if sel.size:
            sel = rng.choice(sel, min(VOXELS_PER_PATIENT, sel.size), replace=False)
            for k in pooled:
                pooled[k].append(maps[k].ravel()[sel])

    rows = []
    for tc, name in TISSUE_NAMES.items():
        if tc in EXCLUDED or not per_tissue[tc]["pO2"]:
            continue
        p, sp, m = TISSUE_PHYSIOLOGY[tc]
        r = {"tissue": name, "n_patients": len(per_tissue[tc]["pO2"])}
        for k, true in (("pO2", p), ("cap", sp), ("met", m)):
            v = np.array(per_tissue[tc][k])
            r[f"{k}_pred_mean"] = float(v.mean()); r[f"{k}_pred_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
            r[f"{k}_assigned"] = true; r[f"{k}_rel_error"] = float((v.mean() - true) / true) if true else np.nan
            r[f"{k}_within_tissue_cv"] = float(np.mean(per_tissue[tc]["cv_" + k]))
        rows.append(r)
    df = pd.DataFrame(rows)
    X = {k: np.concatenate(v) for k, v in pooled.items()}
    corr = {}
    for a, b in (("pO2", "cap"), ("pO2", "met"), ("cap", "met")):
        rho, p = stats.spearmanr(X[a], X[b])
        corr[f"{a}_vs_{b}"] = {"spearman_rho": float(rho), "p": float(p), "n_voxels": int(X[a].size)}
    os.makedirs(SAVE_DIR, exist_ok=True)
    df.to_csv(os.path.join(SAVE_DIR, "latent_identifiability.csv"), index=False)
    with open(os.path.join(SAVE_DIR, "latent_identifiability.json"), "w") as f:
        json.dump({"per_tissue": rows, "latent_correlations": corr,
                   "dose_Gy": DOSE_LEVEL, "rate_Gy_s": DOSE_RATE}, f, indent=2)
    cols = ["tissue", "pO2_pred_mean", "pO2_assigned", "cap_pred_mean", "cap_assigned", "met_pred_mean", "met_assigned"]
    print(df[cols].round(2).to_string(index=False))
    for k, v in corr.items():
        print(f"  Spearman {k}: rho = {v['spearman_rho']:+.2f} (n = {v['n_voxels']} voxels)")


if __name__ == "__main__":
    main()
