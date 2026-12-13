"""
FLASHNet — Physiology Validation (Kaggle T4)
==============================================
THE gate for the interpretability paper.

Loads the trained physics model, runs it on test patients,
extracts the LATENT physiological maps (pO₂, capillary spacing,
metabolic rate), and checks whether they match published tissue
physiology PER TISSUE TYPE.

If the network — which was NEVER told what pO₂ is — recovered:
  gray matter > white matter,  tumor hypoxic,  CSF high,
then the interpretability claim holds and you have a paper.

Uses the full-model checkpoint from the generalization run
(gen_full_best.pt) OR the main model (flashnet_best.pt).
"""

import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)

# Point this to the Path B checkpoint (partial-supervision model).
# After Save Version, add that notebook's output as input and update this path.
CHECKPOINT = ""  # REQUIRED: trained Path B checkpoint (.pt)

SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

PO2_RANGE = (0.0, 60.0)
CAP_SPACING_RANGE = (50.0, 600.0)
MET_RATE_RANGE = (0.5, 30.0)

# Tissue classes (must match preprocessing)
TISSUE_NAMES = {
    0: "air", 1: "bone", 2: "csf", 3: "gray_matter", 4: "white_matter",
    5: "edema", 6: "tumor", 7: "brainstem", 8: "optic_struct",
    9: "eye", 10: "lens", 11: "other_tissue",
}

# Published reference pO₂ per tissue (mmHg) — what the GROUND TRUTH used
# These are the values the PDE solver assigned. The network should
# recover something close IF it learned real physiology from CT.
REFERENCE_PO2 = {
    "gray_matter": 35.0, "white_matter": 25.0, "csf": 40.0,
    "tumor": 8.0, "brainstem": 30.0, "optic_struct": 30.0,
    "eye": 25.0, "lens": 5.0, "edema": 20.0, "bone": 20.0,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# MODEL (physics variant — must match training architecture)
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
# MAIN VALIDATION
# ══════════════════════════════════════════════════════════════
@torch.no_grad()
def main():
    print(f"\n{'='*64}")
    print(f"  FLASHNet — Physiology Validation")
    print(f"  Checkpoint: {os.path.basename(CHECKPOINT)}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*64}\n")

    # Load model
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

    # Test patients
    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    test_ids = split["test"]
    print(f"  Test patients: {len(test_ids)}\n")

    # Accumulate predicted pO₂ per tissue type across all test patients
    pO2_by_tissue = {tc: [] for tc in TISSUE_NAMES}
    cap_by_tissue = {tc: [] for tc in TISSUE_NAMES}
    met_by_tissue = {tc: [] for tc in TISSUE_NAMES}

    print(f"  Processing patients...")
    for i, pid in enumerate(test_ids):
        try:
            input_vol, film, tissue_orig, _ = load_patient_volume(pid)
        except Exception as e:
            print(f"    {pid}: skipped ({e})")
            continue

        input_vol = input_vol.to(DEVICE)
        film = film.to(DEVICE)
        dose_level = film[:, 0] * 15.0

        _, latent = model(input_vol, film, dose_level, return_latent=True)

        pO2_map = latent["pO2"][0, 0].cpu().numpy()  # (D,H,W)
        cap_map = latent["cap"][0, 0].cpu().numpy()
        met_map = latent["met"][0, 0].cpu().numpy()

        # Sample per tissue type
        for tc in TISSUE_NAMES:
            mask = (tissue_orig == tc)
            if mask.sum() > 20:  # need enough voxels
                pO2_by_tissue[tc].append(float(np.mean(pO2_map[mask])))
                cap_by_tissue[tc].append(float(np.mean(cap_map[mask])))
                met_by_tissue[tc].append(float(np.mean(met_map[mask])))

        if (i + 1) % 5 == 0:
            print(f"    {i+1}/{len(test_ids)} done")

    # ── Report predicted vs reference pO₂ ──
    print(f"\n{'='*64}")
    print(f"  LEARNED pO₂ PER TISSUE (predicted vs reference)")
    print(f"{'='*64}")
    print(f"  {'Tissue':<16s}  {'Predicted':>18s}  {'Reference':>10s}  {'Δ':>7s}")
    print(f"  {'─'*58}")

    results = {}
    for tc, name in TISSUE_NAMES.items():
        if name in ("air", "other_tissue"):
            continue
        vals = pO2_by_tissue[tc]
        if not vals:
            continue
        pred_mean = np.mean(vals)
        pred_std = np.std(vals)
        ref = REFERENCE_PO2.get(name, None)
        delta = f"{pred_mean - ref:+.1f}" if ref is not None else "—"
        ref_str = f"{ref:.1f}" if ref is not None else "—"
        print(f"  {name:<16s}  {pred_mean:>7.1f} ± {pred_std:<6.1f} mmHg  {ref_str:>10s}  {delta:>7s}")
        results[name] = {"predicted_mean": round(pred_mean, 2),
                         "predicted_std": round(pred_std, 2),
                         "reference": ref}

    # ── The KEY qualitative checks ──
    print(f"\n{'='*64}")
    print(f"  QUALITATIVE VALIDATION")
    print(f"  SUPERVISED tissues (csf,gm,wm,bone) = sanity check")
    print(f"  HELD-OUT tissues (tumor,brainstem,optic,eye,lens) = THE REAL TEST")
    print(f"{'='*64}")

    def get_mean(name):
        for tc, n in TISSUE_NAMES.items():
            if n == name and pO2_by_tissue[tc]:
                return np.mean(pO2_by_tissue[tc])
        return None

    gm = get_mean("gray_matter")
    wm = get_mean("white_matter")
    csf = get_mean("csf")
    tumor = get_mean("tumor")
    brainstem = get_mean("brainstem")
    optic = get_mean("optic_struct")
    lens = get_mean("lens")
    eye = get_mean("eye")

    # ── Supervised sanity checks (these SHOULD pass — they were anchored) ──
    print(f"\n  SUPERVISED (sanity — anchored during training):")
    sup_checks = []
    if gm is not None and wm is not None:
        sup_checks.append(("Gray matter > White matter", gm > wm, f"{gm:.1f} vs {wm:.1f}"))
    if csf is not None and wm is not None:
        sup_checks.append(("CSF > White matter", csf > wm, f"{csf:.1f} vs {wm:.1f}"))
    for desc, ok, detail in sup_checks:
        print(f"    {'✓' if ok else '✗'}  {desc:<32s}  ({detail})")

    # ── HELD-OUT transfer checks (THE REAL TEST — never supervised) ──
    print(f"\n  HELD-OUT (transfer — NEVER supervised, this is the result):")
    held_checks = []
    if tumor is not None and wm is not None:
        held_checks.append(("Tumor hypoxic (< white matter)", tumor < wm, f"{tumor:.1f} vs {wm:.1f}"))
    if lens is not None and wm is not None:
        held_checks.append(("Lens avascular (< white matter)", lens < wm, f"{lens:.1f} vs {wm:.1f}"))
    if brainstem is not None and gm is not None:
        held_checks.append(("Brainstem moderate (< gray, >tumor)",
                            (brainstem < gm) and (brainstem > (tumor or 0)), f"{brainstem:.1f}"))
    if optic is not None and wm is not None:
        held_checks.append(("Optic in physiological range (15-40)", 15 < optic < 40, f"{optic:.1f}"))

    n_held_pass = 0
    for desc, ok, detail in held_checks:
        print(f"    {'✓ PASS' if ok else '✗ FAIL'}  {desc:<36s}  ({detail})")
        if ok:
            n_held_pass += 1

    print(f"\n  HELD-OUT transfer: {n_held_pass}/{len(held_checks)} recovered")

    # ── Verdict based on HELD-OUT only ──
    print(f"\n{'='*64}")
    if n_held_pass == len(held_checks):
        print(f"  ✓✓ STRONG TRANSFER: network inferred correct physiology in")
        print(f"     tissues it was NEVER supervised on. This is a real,")
        print(f"     non-circular interpretability result. The paper is alive.")
    elif n_held_pass >= max(2, len(held_checks) * 0.6):
        print(f"  ✓ PARTIAL TRANSFER: most held-out tissues recovered.")
        print(f"     Defensible interpretability claim with honest caveats.")
    else:
        print(f"  ✗ NO TRANSFER: held-out tissues did not recover physiology.")
        print(f"     The bottleneck is not identifiable even with anchoring.")
        print(f"     → Go to Path A (honest black-box methods paper).")
    print(f"{'='*64}")

    n_pass = n_held_pass  # for JSON

    # Save
    with open(os.path.join(SAVE_DIR, "physiology_validation.json"), "w") as f:
        json.dump({"per_tissue": results,
                   "checks_passed": n_pass,
                   "checks_total": len(held_checks)}, f, indent=2, default=str)
    print(f"\n  Saved: physiology_validation.json\n")


if __name__ == "__main__":
    main()
