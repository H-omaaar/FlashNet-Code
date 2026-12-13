"""
FLASHNet — Phase 8b: Generalization Test (Kaggle T4)
======================================================
THE decisive experiment. Trains on dose levels {2, 5, 8} Gy,
tests on HELD-OUT {12} Gy that the model never saw.

Compares:
  - full model  (physics-as-layer): uses the real dose equation
  - no_physics  (black-box regressor): can only interpolate

Hypothesis: physics model extrapolates to 12 Gy; black box degrades.

ALSO stratifies error by FMF range:
  - FMF > 0.95  (easy, near-1.0 voxels — dominate the volume)
  - 0.85-0.95   (moderate sparing)
  - FMF < 0.85  (HIGH sparing — optic nerve, brainstem — clinically critical)

Set MODE, run, Save Version. Run once per mode.
"""

import os
import random
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau

# ══════════════════════════════════════════════════════════════
# >>>>>>>>>>  SET THIS, RUN, SAVE VERSION, REPEAT  <<<<<<<<<<
# ══════════════════════════════════════════════════════════════
MODE = "full"   # "full" | "no_physics"
# ══════════════════════════════════════════════════════════════

PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

# THE KEY SPLIT: train on these dose levels, test on held-out
TRAIN_DOSE_LEVELS = [2.0, 5.0, 8.0]
TEST_DOSE_LEVEL = 12.0          # held-out, never seen in training
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]

PATCH_SIZE = 64
BATCH_SIZE = 2
NUM_EPOCHS = 50
LR = 1e-4
PATIENCE = 12
NUM_WORKERS = 2

PO2_RANGE = (0.0, 60.0)
CAP_SPACING_RANGE = (50.0, 600.0)
MET_RATE_RANGE = (0.5, 30.0)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════
class FLASHNetDataset(Dataset):
    def __init__(self, patient_ids, dose_levels, dose_rates, patch_size,
                 augment=True, full_volume=False):
        self.patch_size = patch_size
        self.augment = augment
        self.full_volume = full_volume
        self.samples = []
        for pid in patient_ids:
            proc = os.path.join(PROCESSED_DIR, f"{pid}.npz")
            fmf = os.path.join(FMF_DIR, f"{pid}_fmf.npz")
            if os.path.exists(proc) and os.path.exists(fmf):
                for dl in dose_levels:
                    for dr in dose_rates:
                        self.samples.append((pid, dl, dr, f"d{dl:.0f}_r{dr:.0f}"))
        self._cache = {}

    def __len__(self):
        return len(self.samples)

    def _load(self, pid):
        if pid in self._cache:
            return self._cache[pid]
        proc = np.load(os.path.join(PROCESSED_DIR, f"{pid}.npz"), allow_pickle=True)
        fmf = np.load(os.path.join(FMF_DIR, f"{pid}_fmf.npz"), allow_pickle=True)
        data = {"ct": proc["ct"].astype(np.float32),
                "dose_normalized": fmf["dose_normalized"].astype(np.float32),
                "tissue_map": proc["tissue_map"].astype(np.int64),
                "fmf_data": fmf}
        if len(self._cache) >= 15:
            del self._cache[next(iter(self._cache))]
        self._cache[pid] = data
        return data

    def __getitem__(self, idx):
        pid, dose_level, dose_rate, config_key = self.samples[idx]
        data = self._load(pid)
        ct = data["ct"]; dose_norm = data["dose_normalized"]
        tissue = data["tissue_map"]; fmf_map = data["fmf_data"][config_key].astype(np.float32)

        dose_scaled = dose_norm * dose_level
        ct_norm = np.clip((ct + 1024.0) / 4095.0, 0, 1)
        dose_max = dose_scaled.max()
        dose_01 = dose_scaled / dose_max if dose_max > 0 else dose_scaled
        tissue_norm = tissue.astype(np.float32) / 11.0

        D, H, W = ct.shape
        ps = self.patch_size

        if self.full_volume:
            # For evaluation: center crop to divisible size, no augmentation
            def fit(a, cval=0):
                pad = [(0, max(0, ((d//16+1)*16 if d%16 else d) - d)) for d in a.shape]
                return np.pad(a, pad, constant_values=cval)
            ct_p = fit(ct_norm); dose_p = fit(dose_01)
            tis_p = fit(tissue_norm); fmf_p = fit(fmf_map, 1.0)
            input_vol = np.stack([ct_p, dose_p, tis_p], axis=0)
            film = np.array([dose_level/15.0, dose_rate/500.0], dtype=np.float32)
            return (torch.from_numpy(input_vol), torch.from_numpy(film),
                    torch.from_numpy(fmf_p[np.newaxis]), torch.from_numpy(tis_p[np.newaxis]))

        # Training: random patch
        if D >= ps and H >= ps and W >= ps:
            dosed = np.where(dose_scaled > 0.5)
            if len(dosed[0]) > 10:
                ci = random.randint(0, len(dosed[0]) - 1)
                cz = max(ps//2, min(dosed[0][ci], D - ps//2))
                cy = max(ps//2, min(dosed[1][ci], H - ps//2))
                cx = max(ps//2, min(dosed[2][ci], W - ps//2))
            else:
                cz, cy, cx = D//2, H//2, W//2
            z0 = max(0, min(cz-ps//2, D-ps)); y0 = max(0, min(cy-ps//2, H-ps)); x0 = max(0, min(cx-ps//2, W-ps))
            ct_p = ct_norm[z0:z0+ps, y0:y0+ps, x0:x0+ps]
            dose_p = dose_01[z0:z0+ps, y0:y0+ps, x0:x0+ps]
            tis_p = tissue_norm[z0:z0+ps, y0:y0+ps, x0:x0+ps]
            fmf_p = fmf_map[z0:z0+ps, y0:y0+ps, x0:x0+ps]
        else:
            pad = [(0, max(0, ps-D)), (0, max(0, ps-H)), (0, max(0, ps-W))]
            ct_p = np.pad(ct_norm, pad)[:ps,:ps,:ps]
            dose_p = np.pad(dose_01, pad)[:ps,:ps,:ps]
            tis_p = np.pad(tissue_norm, pad)[:ps,:ps,:ps]
            fmf_p = np.pad(fmf_map, pad, constant_values=1.0)[:ps,:ps,:ps]

        if self.augment:
            if random.random() > 0.5:
                ct_p=np.flip(ct_p,2).copy(); dose_p=np.flip(dose_p,2).copy()
                tis_p=np.flip(tis_p,2).copy(); fmf_p=np.flip(fmf_p,2).copy()
            if random.random() > 0.5:
                ct_p=np.flip(ct_p,1).copy(); dose_p=np.flip(dose_p,1).copy()
                tis_p=np.flip(tis_p,1).copy(); fmf_p=np.flip(fmf_p,1).copy()

        input_vol = np.stack([ct_p, dose_p, tis_p], axis=0)
        film = np.array([dose_level/15.0, dose_rate/500.0], dtype=np.float32)
        return (torch.from_numpy(input_vol), torch.from_numpy(film),
                torch.from_numpy(fmf_p[np.newaxis]), torch.from_numpy(tis_p[np.newaxis]))


# ══════════════════════════════════════════════════════════════
# MODEL (full + no_physics only)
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

class Model(nn.Module):
    def __init__(self, mode, f=32):
        super().__init__()
        self.mode = mode
        self.backbone = UNetBackbone(3, f)
        if mode == "full":
            self.head_pO2 = nn.Conv3d(f, 1, 1)
            self.head_cap = nn.Conv3d(f, 1, 1)
            self.head_met = nn.Conv3d(f, 1, 1)
            self.physics = FlashPhysics()
        else:  # no_physics
            self.head_fmf = nn.Conv3d(f, 1, 1)
    def forward(self, x, film, dose_level):
        feat = self.backbone(x, film)
        dose = dose_level.view(-1, 1, 1, 1, 1)
        if self.mode == "full":
            pO2 = torch.sigmoid(self.head_pO2(feat))*(PO2_RANGE[1]-PO2_RANGE[0])+PO2_RANGE[0]
            cap = torch.sigmoid(self.head_cap(feat))*(CAP_SPACING_RANGE[1]-CAP_SPACING_RANGE[0])+CAP_SPACING_RANGE[0]
            met = torch.sigmoid(self.head_met(feat))*(MET_RATE_RANGE[1]-MET_RATE_RANGE[0])+MET_RATE_RANGE[0]
            return self.physics(pO2, cap, met, dose)
        else:
            return torch.sigmoid(self.head_fmf(feat))*0.5 + 0.5


# ══════════════════════════════════════════════════════════════
# TRAIN / EVAL
# ══════════════════════════════════════════════════════════════
def train_epoch(model, loader, opt, device):
    model.train(); tot = 0; n = 0
    for x, film, target, tissue in loader:
        x, film, target = x.to(device), film.to(device), target.to(device)
        dose_level = film[:, 0] * 15.0
        opt.zero_grad()
        pred = model(x, film, dose_level)
        loss = F.mse_loss(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item(); n += 1
    return tot / max(n, 1)

@torch.no_grad()
def eval_stratified(model, loader, device):
    """Evaluate MAE overall and stratified by FMF range."""
    model.eval()
    errs = {"all": [], "easy": [], "moderate": [], "high_sparing": []}
    for x, film, target, tissue in loader:
        x, film, target = x.to(device), film.to(device), target.to(device)
        dose_level = film[:, 0] * 15.0
        pred = model(x, film, dose_level)

        abs_err = torch.abs(pred - target)
        t = target

        # Only consider dosed, non-tumor voxels (tissue not air/tumor)
        tis = tissue.to(device)
        valid = (tis > 0.05) & ~((tis > 0.5) & (tis < 0.6))  # exclude air & tumor

        easy = valid & (t > 0.95)
        mod = valid & (t <= 0.95) & (t > 0.85)
        high = valid & (t <= 0.85)

        if valid.any(): errs["all"].append(abs_err[valid].mean().item())
        if easy.any(): errs["easy"].append(abs_err[easy].mean().item())
        if mod.any(): errs["moderate"].append(abs_err[mod].mean().item())
        if high.any(): errs["high_sparing"].append(abs_err[high].mean().item())

    return {k: (np.mean(v) if v else float("nan")) for k, v in errs.items()}


def main():
    print(f"\n{'='*60}")
    print(f"  FLASHNet Generalization Test — MODE = '{MODE}'")
    print(f"  Train dose levels: {TRAIN_DOSE_LEVELS} Gy")
    print(f"  TEST (held-out):   {TEST_DOSE_LEVEL} Gy  ← never seen")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    train_ids, test_ids = split["train"], split["test"]
    print(f"  Patients: {len(train_ids)} train / {len(test_ids)} test\n")

    # Training data: only {2,5,8} Gy
    train_ds = FLASHNetDataset(train_ids, TRAIN_DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, augment=True)
    # Test data: ONLY the held-out 12 Gy, full volumes
    test_ds = FLASHNetDataset(test_ids, [TEST_DOSE_LEVEL], DOSE_RATES, PATCH_SIZE, augment=False, full_volume=True)
    # Also a seen-dose test for reference (8 Gy on test patients)
    seen_ds = FLASHNetDataset(test_ids, [8.0], DOSE_RATES, PATCH_SIZE, augment=False, full_volume=True)

    print(f"  Train samples: {len(train_ds)}")
    print(f"  Test @ {TEST_DOSE_LEVEL}Gy (unseen): {len(test_ds)}")
    print(f"  Test @ 8Gy (seen ref):  {len(seen_ds)}\n")

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    test_loader = DataLoader(test_ds, 1, shuffle=False, num_workers=NUM_WORKERS)
    seen_loader = DataLoader(seen_ds, 1, shuffle=False, num_workers=NUM_WORKERS)

    model = Model(MODE, f=32).to(DEVICE)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=6)

    best = float("inf"); patience = 0
    print(f"  {'Ep':<4s}  {'Train':>9s}  {'LR':>9s}")
    print(f"  {'─'*28}")
    for epoch in range(1, NUM_EPOCHS + 1):
        tr = train_epoch(model, train_loader, opt, DEVICE)
        sched.step(tr)
        lr = opt.param_groups[0]["lr"]
        if tr < best:
            best = tr; patience = 0
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"gen_{MODE}_best.pt"))
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"\n  Early stop at epoch {epoch}")
                break
        if epoch % 5 == 0 or epoch == 1:
            print(f"  {epoch:<4d}  {tr:>9.6f}  {lr:>9.1e}")

    # ── Evaluate on held-out 12 Gy AND seen 8 Gy ──
    print(f"\n  {'='*56}")
    print(f"  EVALUATION — MODE '{MODE}'")
    print(f"  {'='*56}")

    unseen = eval_stratified(model, test_loader, DEVICE)
    seen = eval_stratified(model, seen_loader, DEVICE)

    print(f"\n  Held-out 12 Gy (UNSEEN dose):")
    print(f"    Overall MAE:       {unseen['all']:.5f}")
    print(f"    FMF>0.95 (easy):   {unseen['easy']:.5f}")
    print(f"    0.85-0.95 (mod):   {unseen['moderate']:.5f}")
    print(f"    FMF<0.85 (HIGH):   {unseen['high_sparing']:.5f}  ← clinically critical")

    print(f"\n  Reference 8 Gy (SEEN dose):")
    print(f"    Overall MAE:       {seen['all']:.5f}")
    print(f"    FMF<0.85 (HIGH):   {seen['high_sparing']:.5f}")

    # Degradation: how much worse on unseen vs seen (high-sparing region)
    if not np.isnan(unseen['high_sparing']) and not np.isnan(seen['high_sparing']):
        degrade = unseen['high_sparing'] / max(seen['high_sparing'], 1e-8)
        print(f"\n  Extrapolation degradation (high-sparing, unseen/seen): {degrade:.2f}×")

    result = {"mode": MODE, "unseen_12Gy": unseen, "seen_8Gy": seen}
    with open(os.path.join(SAVE_DIR, f"gen_{MODE}_result.json"), "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n  Saved: gen_{MODE}_best.pt + gen_{MODE}_result.json")
    print(f"  {'='*56}")
    print(f"\n  *** SAVE VERSION NOW ***")
    print(f"  Then set MODE = 'no_physics' and run again.\n")


if __name__ == "__main__":
    main()
