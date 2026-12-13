"""
FLASHNet — Phase 8: Ablation Studies (Kaggle T4)
==================================================
Trains ablation variants to prove each design choice matters.
Change MODE at the top, run, Save Version. Repeat for each mode.

MODES:
  "full"            — reference (physics layer + FiLM + physio reg)
  "no_physics"      — replace ODE layer with direct conv regression
  "no_film"         — remove FiLM conditioning
  "physics_as_loss" — PINN baseline: predict FMF directly, ODE as loss penalty

Each variant maps to one sentence in the paper:
  "Removing X degraded MAE from 0.0061 to Y, confirming X is essential."

Uses the SAME split as the main model for fair comparison.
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
MODE = "no_physics"   # "full" | "no_physics" | "no_film" | "physics_as_loss"
# ══════════════════════════════════════════════════════════════

PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]

PATCH_SIZE = 64
BATCH_SIZE = 2
NUM_EPOCHS = 60
LR = 1e-4
PATIENCE = 12
NUM_WORKERS = 2

PO2_RANGE = (0.0, 60.0)
CAP_SPACING_RANGE = (50.0, 600.0)
MET_RATE_RANGE = (0.5, 30.0)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# DATASET (identical to main training)
# ══════════════════════════════════════════════════════════════
class FLASHNetDataset(Dataset):
    def __init__(self, patient_ids, processed_dir, fmf_dir,
                 dose_levels, dose_rates, patch_size, augment=True):
        self.processed_dir = processed_dir
        self.fmf_dir = fmf_dir
        self.patch_size = patch_size
        self.augment = augment
        self.samples = []
        for pid in patient_ids:
            proc_path = os.path.join(processed_dir, f"{pid}.npz")
            fmf_path = os.path.join(fmf_dir, f"{pid}_fmf.npz")
            if os.path.exists(proc_path) and os.path.exists(fmf_path):
                for dl in dose_levels:
                    for dr in dose_rates:
                        self.samples.append((pid, dl, dr, f"d{dl:.0f}_r{dr:.0f}"))
        self._cache = {}

    def __len__(self):
        return len(self.samples)

    def _load_patient(self, pid):
        if pid in self._cache:
            return self._cache[pid]
        proc = np.load(os.path.join(self.processed_dir, f"{pid}.npz"), allow_pickle=True)
        fmf = np.load(os.path.join(self.fmf_dir, f"{pid}_fmf.npz"), allow_pickle=True)
        data = {
            "ct": proc["ct"].astype(np.float32),
            "dose_normalized": fmf["dose_normalized"].astype(np.float32),
            "tissue_map": proc["tissue_map"].astype(np.int64),
            "fmf_data": fmf,
        }
        if len(self._cache) >= 20:
            del self._cache[next(iter(self._cache))]
        self._cache[pid] = data
        return data

    def __getitem__(self, idx):
        pid, dose_level, dose_rate, config_key = self.samples[idx]
        data = self._load_patient(pid)
        ct = data["ct"]
        dose_norm = data["dose_normalized"]
        tissue = data["tissue_map"]
        fmf_map = data["fmf_data"][config_key].astype(np.float32)

        dose_scaled = dose_norm * dose_level
        ct_norm = np.clip((ct + 1024.0) / 4095.0, 0, 1)
        dose_max = dose_scaled.max()
        dose_01 = dose_scaled / dose_max if dose_max > 0 else dose_scaled
        tissue_norm = tissue.astype(np.float32) / 11.0

        D, H, W = ct.shape
        ps = self.patch_size
        if D >= ps and H >= ps and W >= ps:
            dosed = np.where(dose_scaled > 0.5)
            if len(dosed[0]) > 10:
                ci = random.randint(0, len(dosed[0]) - 1)
                cz = max(ps//2, min(dosed[0][ci], D - ps//2))
                cy = max(ps//2, min(dosed[1][ci], H - ps//2))
                cx = max(ps//2, min(dosed[2][ci], W - ps//2))
            else:
                cz, cy, cx = D//2, H//2, W//2
            z0 = max(0, min(cz - ps//2, D - ps))
            y0 = max(0, min(cy - ps//2, H - ps))
            x0 = max(0, min(cx - ps//2, W - ps))
            ct_patch = ct_norm[z0:z0+ps, y0:y0+ps, x0:x0+ps]
            dose_patch = dose_01[z0:z0+ps, y0:y0+ps, x0:x0+ps]
            tissue_patch = tissue_norm[z0:z0+ps, y0:y0+ps, x0:x0+ps]
            fmf_patch = fmf_map[z0:z0+ps, y0:y0+ps, x0:x0+ps]
        else:
            pad = [(0, max(0, ps-D)), (0, max(0, ps-H)), (0, max(0, ps-W))]
            ct_patch = np.pad(ct_norm, pad)[:ps, :ps, :ps]
            dose_patch = np.pad(dose_01, pad)[:ps, :ps, :ps]
            tissue_patch = np.pad(tissue_norm, pad)[:ps, :ps, :ps]
            fmf_patch = np.pad(fmf_map, pad, constant_values=1.0)[:ps, :ps, :ps]

        if self.augment:
            if random.random() > 0.5:
                ct_patch = np.flip(ct_patch, 2).copy(); dose_patch = np.flip(dose_patch, 2).copy()
                tissue_patch = np.flip(tissue_patch, 2).copy(); fmf_patch = np.flip(fmf_patch, 2).copy()
            if random.random() > 0.5:
                ct_patch = np.flip(ct_patch, 1).copy(); dose_patch = np.flip(dose_patch, 1).copy()
                tissue_patch = np.flip(tissue_patch, 1).copy(); fmf_patch = np.flip(fmf_patch, 1).copy()

        input_vol = np.stack([ct_patch, dose_patch, tissue_patch], axis=0)
        film = np.array([dose_level / 15.0, dose_rate / 500.0], dtype=np.float32)
        target = fmf_patch[np.newaxis]
        return (torch.from_numpy(input_vol), torch.from_numpy(film), torch.from_numpy(target))


# ══════════════════════════════════════════════════════════════
# BUILDING BLOCKS
# ══════════════════════════════════════════════════════════════
class FiLMLayer(nn.Module):
    def __init__(self, n_scalars, n_channels, enabled=True):
        super().__init__()
        self.enabled = enabled
        if enabled:
            self.fc = nn.Linear(n_scalars, n_channels * 2)

    def forward(self, x, scalars):
        if not self.enabled:
            return x
        params = self.fc(scalars)
        gamma, beta = params.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta


class ResBlock3D(nn.Module):
    def __init__(self, channels, film_enabled=True):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.bn1 = nn.InstanceNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.bn2 = nn.InstanceNorm3d(channels)
        self.film = FiLMLayer(2, channels, enabled=film_enabled)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, film_scalars):
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.film(out, film_scalars)
        return self.act(out + residual)


class UNetBackbone(nn.Module):
    """Shared 3D U-Net. Output heads differ by mode."""
    def __init__(self, in_channels=3, base_filters=32, film_enabled=True):
        super().__init__()
        f = base_filters
        self.film_enabled = film_enabled
        self.enc1 = nn.Sequential(nn.Conv3d(in_channels, f, 3, padding=1),
                                   nn.InstanceNorm3d(f), nn.LeakyReLU(0.2, True))
        self.res1 = ResBlock3D(f, film_enabled)
        self.down1 = nn.Conv3d(f, f*2, 2, stride=2)
        self.enc2 = nn.Sequential(nn.Conv3d(f*2, f*2, 3, padding=1),
                                   nn.InstanceNorm3d(f*2), nn.LeakyReLU(0.2, True))
        self.res2 = ResBlock3D(f*2, film_enabled)
        self.down2 = nn.Conv3d(f*2, f*4, 2, stride=2)
        self.enc3 = nn.Sequential(nn.Conv3d(f*4, f*4, 3, padding=1),
                                   nn.InstanceNorm3d(f*4), nn.LeakyReLU(0.2, True))
        self.res3 = ResBlock3D(f*4, film_enabled)
        self.down3 = nn.Conv3d(f*4, f*8, 2, stride=2)
        self.bottleneck = ResBlock3D(f*8, film_enabled)
        self.up3 = nn.ConvTranspose3d(f*8, f*4, 2, stride=2)
        self.dec3 = ResBlock3D(f*4, film_enabled)
        self.up2 = nn.ConvTranspose3d(f*4, f*2, 2, stride=2)
        self.dec2 = ResBlock3D(f*2, film_enabled)
        self.up1 = nn.ConvTranspose3d(f*2, f, 2, stride=2)
        self.dec1 = ResBlock3D(f, film_enabled)

    def forward(self, x, film):
        e1 = self.res1(self.enc1(x), film); d1 = self.down1(e1)
        e2 = self.res2(self.enc2(d1), film); d2 = self.down2(e2)
        e3 = self.res3(self.enc3(d2), film); d3 = self.down3(e3)
        b = self.bottleneck(d3, film)
        u3 = self.up3(b)
        if u3.shape != e3.shape:
            u3 = F.pad(u3, [0, e3.shape[4]-u3.shape[4], 0, e3.shape[3]-u3.shape[3], 0, e3.shape[2]-u3.shape[2]])
        u3 = self.dec3(u3 + e3, film)
        u2 = self.up2(u3)
        if u2.shape != e2.shape:
            u2 = F.pad(u2, [0, e2.shape[4]-u2.shape[4], 0, e2.shape[3]-u2.shape[3], 0, e2.shape[2]-u2.shape[2]])
        u2 = self.dec2(u2 + e2, film)
        u1 = self.up1(u2)
        if u1.shape != e1.shape:
            u1 = F.pad(u1, [0, e1.shape[4]-u1.shape[4], 0, e1.shape[3]-u1.shape[3], 0, e1.shape[2]-u1.shape[2]])
        u1 = self.dec1(u1 + e1, film)
        return u1


class DifferentiableFlashPhysics(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("alpha", torch.tensor(1.3))
        self.register_buffer("D_O2", torch.tensor(2.0e-5))
        self.register_buffer("G_RAD", torch.tensor(0.5))
        self.register_buffer("OER_MAX", torch.tensor(3.0))
        self.register_buffer("K_OER", torch.tensor(3.0 * 1.3))

    def compute_oer(self, C):
        C = torch.clamp(C, min=0.0)
        return (self.OER_MAX * C + self.K_OER) / (C + self.K_OER + 1e-8)

    def forward(self, pO2, cap_spacing, met_rate, dose):
        C_cap = pO2 * self.alpha
        R = cap_spacing * 0.5 * 1e-4
        C_avg_ss = torch.clamp(C_cap - met_rate * R.pow(2) / (8.0 * self.D_O2), min=0.0)
        C_avg_dep = torch.clamp(C_avg_ss - 0.75 * self.G_RAD * dose, min=0.0)
        fmf = self.compute_oer(C_avg_dep) / (self.compute_oer(C_avg_ss) + 1e-8)
        return torch.clamp(fmf, 0.0, 1.0)


# ══════════════════════════════════════════════════════════════
# MODEL VARIANTS
# ══════════════════════════════════════════════════════════════
class FLASHNetVariant(nn.Module):
    """
    Single model class that switches architecture by mode.
      full            → physiology heads → physics layer
      no_physics      → direct FMF regression head (no physics)
      no_film         → full but FiLM disabled
      physics_as_loss → direct FMF head + physics computed for loss penalty
    """
    def __init__(self, mode, base_filters=32):
        super().__init__()
        self.mode = mode
        film_enabled = (mode != "no_film")
        self.backbone = UNetBackbone(3, base_filters, film_enabled)
        f = base_filters

        if mode in ("full", "no_film"):
            # Physiology heads → physics layer
            self.head_pO2 = nn.Conv3d(f, 1, 1)
            self.head_cap = nn.Conv3d(f, 1, 1)
            self.head_met = nn.Conv3d(f, 1, 1)
            self.physics = DifferentiableFlashPhysics()
        elif mode == "no_physics":
            # Direct FMF regression
            self.head_fmf = nn.Conv3d(f, 1, 1)
        elif mode == "physics_as_loss":
            # Direct FMF + physiology heads (physics used only in loss)
            self.head_fmf = nn.Conv3d(f, 1, 1)
            self.head_pO2 = nn.Conv3d(f, 1, 1)
            self.head_cap = nn.Conv3d(f, 1, 1)
            self.head_met = nn.Conv3d(f, 1, 1)
            self.physics = DifferentiableFlashPhysics()

    def _physio(self, feat):
        pO2 = torch.sigmoid(self.head_pO2(feat)) * (PO2_RANGE[1]-PO2_RANGE[0]) + PO2_RANGE[0]
        cap = torch.sigmoid(self.head_cap(feat)) * (CAP_SPACING_RANGE[1]-CAP_SPACING_RANGE[0]) + CAP_SPACING_RANGE[0]
        met = torch.sigmoid(self.head_met(feat)) * (MET_RATE_RANGE[1]-MET_RATE_RANGE[0]) + MET_RATE_RANGE[0]
        return pO2, cap, met

    def forward(self, input_vol, film, dose_level):
        feat = self.backbone(input_vol, film)
        dose = dose_level.view(-1, 1, 1, 1, 1)
        latent = {}

        if self.mode in ("full", "no_film"):
            pO2, cap, met = self._physio(feat)
            fmf = self.physics(pO2, cap, met, dose)
            latent = {"pO2": pO2, "cap_spacing": cap, "met_rate": met}
            return fmf, latent, None

        elif self.mode == "no_physics":
            fmf = torch.sigmoid(self.head_fmf(feat)) * 0.5 + 0.5  # FMF in [0.5, 1.0]
            return fmf, latent, None

        elif self.mode == "physics_as_loss":
            fmf = torch.sigmoid(self.head_fmf(feat)) * 0.5 + 0.5
            pO2, cap, met = self._physio(feat)
            fmf_physics = self.physics(pO2, cap, met, dose)  # for loss penalty
            latent = {"pO2": pO2, "cap_spacing": cap, "met_rate": met}
            return fmf, latent, fmf_physics


# ══════════════════════════════════════════════════════════════
# LOSS
# ══════════════════════════════════════════════════════════════
def compute_loss(mode, fmf_pred, fmf_target, latent, fmf_physics, tissue_ch):
    loss_fmf = F.mse_loss(fmf_pred, fmf_target)

    # Boundary loss (tumor/air → FMF=1)
    tumor_mask = (tissue_ch > 0.5) & (tissue_ch < 0.6)
    air_mask = tissue_ch < 0.05
    bmask = (tumor_mask | air_mask).float()
    nb = bmask.sum()
    loss_boundary = ((fmf_pred - 1.0).pow(2) * bmask).sum() / nb if nb > 0 else torch.tensor(0.0, device=fmf_pred.device)

    loss = loss_fmf + 0.5 * loss_boundary

    # Physio regularization (only where physiology heads exist)
    if mode in ("full", "no_film", "physics_as_loss") and "pO2" in latent:
        pO2 = latent["pO2"]
        loss_physio = torch.mean(F.relu(pO2 - 55.0)) + torch.mean(F.relu(1.0 - pO2))
        loss = loss + 0.1 * loss_physio

    # Physics-as-loss: penalize disagreement between predicted FMF and physics FMF
    if mode == "physics_as_loss" and fmf_physics is not None:
        loss_physics_consistency = F.mse_loss(fmf_pred, fmf_physics)
        loss = loss + 0.3 * loss_physics_consistency

    return loss, loss_fmf.item()


# ══════════════════════════════════════════════════════════════
# TRAIN / VAL
# ══════════════════════════════════════════════════════════════
def run_epoch(model, loader, optimizer, mode, device, train=True):
    model.train() if train else model.eval()
    total_fmf, total_mae, n = 0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for input_vol, film, target in loader:
            input_vol, film, target = input_vol.to(device), film.to(device), target.to(device)
            dose_level = film[:, 0] * 15.0
            tissue_ch = input_vol[:, 2:3]
            if train:
                optimizer.zero_grad()
            fmf_pred, latent, fmf_physics = model(input_vol, film, dose_level)
            loss, fmf_val = compute_loss(mode, fmf_pred, target, latent, fmf_physics, tissue_ch)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total_fmf += fmf_val
            total_mae += F.l1_loss(fmf_pred, target).item()
            n += 1
    return total_fmf / max(n, 1), total_mae / max(n, 1)


def main():
    print(f"\n{'='*60}")
    print(f"  FLASHNet Ablation — MODE = '{MODE}'")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}\n")

    # Load the SAME split used for the main model
    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    train_ids, val_ids = split["train"], split["val"]
    print(f"  Split (from saved): {len(train_ids)} train / {len(val_ids)} val")

    train_ds = FLASHNetDataset(train_ids, PROCESSED_DIR, FMF_DIR, DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, True)
    val_ds = FLASHNetDataset(val_ids, PROCESSED_DIR, FMF_DIR, DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, False)
    print(f"  Train: {len(train_ds)}  Val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = FLASHNetVariant(MODE, base_filters=32).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters: {n_params:,}\n")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=7)

    best_val = float("inf")
    best_mae = float("inf")
    patience_counter = 0

    print(f"  {'Ep':<4s}  {'Train':>8s}  {'Val':>8s}  {'MAE':>8s}  {'LR':>9s}  Status")
    print(f"  {'─'*50}")

    for epoch in range(1, NUM_EPOCHS + 1):
        tr, _ = run_epoch(model, train_loader, optimizer, MODE, DEVICE, train=True)
        vl, mae = run_epoch(model, val_loader, optimizer, MODE, DEVICE, train=False)
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(vl)

        status = ""
        if vl < best_val:
            best_val, best_mae = vl, mae
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"ablation_{MODE}_best.pt"))
            status = "★"
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n  Early stop at epoch {epoch}")
                break
        print(f"  {epoch:<4d}  {tr:>8.5f}  {vl:>8.5f}  {mae:>8.5f}  {lr:>9.1e}  {status}")

    # Save result summary
    result = {"mode": MODE, "best_val_fmf": best_val, "best_mae": best_mae, "n_params": n_params}
    with open(os.path.join(SAVE_DIR, f"ablation_{MODE}_result.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  MODE '{MODE}' done.")
    print(f"  Best Val FMF: {best_val:.5f}   Best MAE: {best_mae:.5f}")
    print(f"  Saved: ablation_{MODE}_best.pt + result.json")
    print(f"{'='*60}")
    print(f"\n  *** SAVE VERSION NOW ***")
    print(f"  Then change MODE and re-run for the next ablation.\n")


if __name__ == "__main__":
    main()
