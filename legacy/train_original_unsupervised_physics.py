"""
FLASHNet — Complete Training Pipeline (Kaggle T4)
===================================================
Phase 5: Dataset & DataLoader
Phase 6: Architecture (Encoder + Differentiable Physics Layer)
Phase 7: Training Loop

Run as a Kaggle notebook with GPU T4 enabled.
Dataset paths point to uploaded Kaggle datasets.

Architecture:
  CT + Dose + Tissue → 3D Encoder (FiLM-conditioned) → pO₂, λ, m (latent physiology)
       → Differentiable Analytical Physics Layer → FMF prediction

The physics layer solves the oxygen depletion equation in closed form:
  Steady-state: C_mid = C_cap - m·R²/(4D)     (analytical Poisson solution)
  FLASH depletion: C_mid_dep = C_mid - g·dose  (uniform during short pulse)
  FMF = OER(C_avg_depleted) / OER(C_avg_steady)

All physics is exact, differentiable, and has ZERO learnable weights.
Gradients flow through the physics back to the encoder via autograd.
"""

import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from tqdm.auto import tqdm

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]

PATCH_SIZE = 64
BATCH_SIZE = 2
NUM_EPOCHS = 100
LR = 1e-4
PATIENCE = 15
NUM_WORKERS = 2

SEED = 42
TRAIN_RATIO = 0.78
VAL_RATIO = 0.11

# Physiology bounds for sigmoid scaling
PO2_RANGE = (0.0, 60.0)        # mmHg
CAP_SPACING_RANGE = (50.0, 600.0)  # μm
MET_RATE_RANGE = (0.5, 30.0)   # μM/s

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# PHASE 5: DATASET
# ══════════════════════════════════════════════════════════════
class FLASHNetDataset(Dataset):
    """
    Each sample: one patient × one (dose_level, dose_rate) configuration.
    Returns: input_volume (3ch), film_scalars (2), fmf_target (1ch)
    """

    def __init__(self, patient_ids, processed_dir, fmf_dir,
                 dose_levels, dose_rates, patch_size, augment=True):
        self.processed_dir = processed_dir
        self.fmf_dir = fmf_dir
        self.patch_size = patch_size
        self.augment = augment

        # Build sample index: (patient_id, dose_level, dose_rate)
        self.samples = []
        for pid in patient_ids:
            proc_path = os.path.join(processed_dir, f"{pid}.npz")
            fmf_path = os.path.join(fmf_dir, f"{pid}_fmf.npz")
            if os.path.exists(proc_path) and os.path.exists(fmf_path):
                for dl in dose_levels:
                    for dr in dose_rates:
                        config_key = f"d{dl:.0f}_r{dr:.0f}"
                        self.samples.append((pid, dl, dr, config_key))

        # Cache for loaded volumes (saves I/O on repeated access)
        self._cache = {}

    def __len__(self):
        return len(self.samples)

    def _load_patient(self, pid):
        if pid in self._cache:
            return self._cache[pid]

        proc = np.load(os.path.join(self.processed_dir, f"{pid}.npz"),
                       allow_pickle=True)
        fmf = np.load(os.path.join(self.fmf_dir, f"{pid}_fmf.npz"),
                       allow_pickle=True)

        data = {
            "ct": proc["ct"].astype(np.float32),
            "dose_normalized": fmf["dose_normalized"].astype(np.float32),
            "tissue_map": proc["tissue_map"].astype(np.int64),
            "fmf_data": fmf,
        }

        # Keep cache small (max 20 patients in memory)
        if len(self._cache) >= 20:
            oldest = next(iter(self._cache))
            del self._cache[oldest]
        self._cache[pid] = data

        return data

    def __getitem__(self, idx):
        pid, dose_level, dose_rate, config_key = self.samples[idx]
        data = self._load_patient(pid)

        ct = data["ct"]
        dose_norm = data["dose_normalized"]
        tissue = data["tissue_map"]
        fmf_map = data["fmf_data"][config_key].astype(np.float32)

        # Scale dose to this level
        dose_scaled = dose_norm * dose_level

        # Normalize CT: shift HU to [0, 1] range
        ct_norm = (ct - (-1024.0)) / (3071.0 - (-1024.0))
        ct_norm = np.clip(ct_norm, 0, 1)

        # Normalize dose to [0, 1] within this volume
        dose_max = dose_scaled.max()
        if dose_max > 0:
            dose_01 = dose_scaled / dose_max
        else:
            dose_01 = dose_scaled

        # Tissue map: normalize to [0, 1] (12 classes)
        tissue_norm = tissue.astype(np.float32) / 11.0

        # Random patch extraction
        D, H, W = ct.shape
        ps = self.patch_size

        if D >= ps and H >= ps and W >= ps:
            # Try to center patch on dosed region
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
            # Pad if volume is smaller than patch
            pad = [(0, max(0, ps-D)), (0, max(0, ps-H)), (0, max(0, ps-W))]
            ct_patch = np.pad(ct_norm, pad, mode="constant")[:ps, :ps, :ps]
            dose_patch = np.pad(dose_01, pad, mode="constant")[:ps, :ps, :ps]
            tissue_patch = np.pad(tissue_norm, pad, mode="constant")[:ps, :ps, :ps]
            fmf_patch = np.pad(fmf_map, pad, mode="constant", constant_values=1.0)[:ps, :ps, :ps]

        # Data augmentation
        if self.augment:
            if random.random() > 0.5:
                ct_patch = np.flip(ct_patch, axis=2).copy()
                dose_patch = np.flip(dose_patch, axis=2).copy()
                tissue_patch = np.flip(tissue_patch, axis=2).copy()
                fmf_patch = np.flip(fmf_patch, axis=2).copy()
            if random.random() > 0.5:
                ct_patch = np.flip(ct_patch, axis=1).copy()
                dose_patch = np.flip(dose_patch, axis=1).copy()
                tissue_patch = np.flip(tissue_patch, axis=1).copy()
                fmf_patch = np.flip(fmf_patch, axis=1).copy()

        # Stack input: (3, D, H, W)
        input_vol = np.stack([ct_patch, dose_patch, tissue_patch], axis=0)

        # FiLM conditioning scalars (normalized to ~[0, 1])
        film = np.array([dose_level / 15.0, dose_rate / 500.0], dtype=np.float32)

        # Target: (1, D, H, W)
        target = fmf_patch[np.newaxis]

        return (torch.from_numpy(input_vol),
                torch.from_numpy(film),
                torch.from_numpy(target))


# ══════════════════════════════════════════════════════════════
# PHASE 6: ARCHITECTURE
# ══════════════════════════════════════════════════════════════

# ── FiLM Layer ──
class FiLMLayer(nn.Module):
    """Feature-wise Linear Modulation: γ⊙x + β from scalar conditioning."""
    def __init__(self, n_scalars, n_channels):
        super().__init__()
        self.fc = nn.Linear(n_scalars, n_channels * 2)

    def forward(self, x, scalars):
        params = self.fc(scalars)  # (B, 2*C)
        gamma, beta = params.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1, 1)
        beta = beta.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return x * (1 + gamma) + beta


# ── Residual Block with FiLM ──
class ResBlock3D(nn.Module):
    def __init__(self, channels, n_film_scalars=2):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.bn1 = nn.InstanceNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.bn2 = nn.InstanceNorm3d(channels)
        self.film = FiLMLayer(n_film_scalars, channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, film_scalars):
        residual = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.film(out, film_scalars)
        out = self.act(out + residual)
        return out


# ── Encoder (3D U-Net backbone) ──
class PhysiologyEncoder(nn.Module):
    """
    3D U-Net encoder that outputs 3 physiological parameter maps:
      - pO₂ (baseline oxygen tension, mmHg)
      - λ (capillary spacing, μm)
      - m (metabolic rate, μM/s)

    Each is bounded by sigmoid to its physiological range.
    These are LATENT VARIABLES — never directly supervised.
    """

    def __init__(self, in_channels=3, base_filters=32):
        super().__init__()
        f = base_filters  # 32

        # Encoder path
        self.enc1 = nn.Sequential(
            nn.Conv3d(in_channels, f, 3, padding=1),
            nn.InstanceNorm3d(f), nn.LeakyReLU(0.2, True))
        self.res1 = ResBlock3D(f)
        self.down1 = nn.Conv3d(f, f*2, 2, stride=2)

        self.enc2 = nn.Sequential(
            nn.Conv3d(f*2, f*2, 3, padding=1),
            nn.InstanceNorm3d(f*2), nn.LeakyReLU(0.2, True))
        self.res2 = ResBlock3D(f*2)
        self.down2 = nn.Conv3d(f*2, f*4, 2, stride=2)

        self.enc3 = nn.Sequential(
            nn.Conv3d(f*4, f*4, 3, padding=1),
            nn.InstanceNorm3d(f*4), nn.LeakyReLU(0.2, True))
        self.res3 = ResBlock3D(f*4)
        self.down3 = nn.Conv3d(f*4, f*8, 2, stride=2)

        # Bottleneck
        self.bottleneck = ResBlock3D(f*8)

        # Decoder path
        self.up3 = nn.ConvTranspose3d(f*8, f*4, 2, stride=2)
        self.dec3 = ResBlock3D(f*4)

        self.up2 = nn.ConvTranspose3d(f*4, f*2, 2, stride=2)
        self.dec2 = ResBlock3D(f*2)

        self.up1 = nn.ConvTranspose3d(f*2, f, 2, stride=2)
        self.dec1 = ResBlock3D(f)

        # Output heads: 3 physiological parameters
        self.head_pO2 = nn.Conv3d(f, 1, 1)
        self.head_cap = nn.Conv3d(f, 1, 1)
        self.head_met = nn.Conv3d(f, 1, 1)

    def forward(self, x, film_scalars):
        # Encoder
        e1 = self.enc1(x)
        e1 = self.res1(e1, film_scalars)
        d1 = self.down1(e1)

        e2 = self.enc2(d1)
        e2 = self.res2(e2, film_scalars)
        d2 = self.down2(e2)

        e3 = self.enc3(d2)
        e3 = self.res3(e3, film_scalars)
        d3 = self.down3(e3)

        # Bottleneck
        b = self.bottleneck(d3, film_scalars)

        # Decoder with skip connections
        u3 = self.up3(b)
        # Handle size mismatch from non-divisible dimensions
        if u3.shape != e3.shape:
            u3 = F.pad(u3, [0, e3.shape[4]-u3.shape[4],
                            0, e3.shape[3]-u3.shape[3],
                            0, e3.shape[2]-u3.shape[2]])
        u3 = self.dec3(u3 + e3, film_scalars)

        u2 = self.up2(u3)
        if u2.shape != e2.shape:
            u2 = F.pad(u2, [0, e2.shape[4]-u2.shape[4],
                            0, e2.shape[3]-u2.shape[3],
                            0, e2.shape[2]-u2.shape[2]])
        u2 = self.dec2(u2 + e2, film_scalars)

        u1 = self.up1(u2)
        if u1.shape != e1.shape:
            u1 = F.pad(u1, [0, e1.shape[4]-u1.shape[4],
                            0, e1.shape[3]-u1.shape[3],
                            0, e1.shape[2]-u1.shape[2]])
        u1 = self.dec1(u1 + e1, film_scalars)

        # Physiological parameter maps (sigmoid-bounded)
        pO2 = torch.sigmoid(self.head_pO2(u1)) * (PO2_RANGE[1] - PO2_RANGE[0]) + PO2_RANGE[0]
        cap = torch.sigmoid(self.head_cap(u1)) * (CAP_SPACING_RANGE[1] - CAP_SPACING_RANGE[0]) + CAP_SPACING_RANGE[0]
        met = torch.sigmoid(self.head_met(u1)) * (MET_RATE_RANGE[1] - MET_RATE_RANGE[0]) + MET_RATE_RANGE[0]

        return pO2, cap, met


# ── Differentiable Physics Layer ──
class DifferentiableFlashPhysics(nn.Module):
    """
    Analytical solution to the oxygen depletion PDE.
    ZERO learnable weights — pure physics.

    Steady-state O₂ at midpoint between capillaries:
      C_mid = max(0, C_cap - m·R²/(4D))

    Volume-averaged O₂ (cylindrical geometry):
      C_avg = C_cap - m·R²/(8D)    (clamped)

    FLASH depletion (uniform, since τ_diff >> τ_pulse):
      ΔC = g·dose    (constant radiolytic consumption)

    FMF = OER(C_avg_depleted) / OER(C_avg_steady)
    """

    def __init__(self):
        super().__init__()
        # Physical constants (NOT learnable)
        self.register_buffer("alpha", torch.tensor(1.3))       # μM/mmHg
        self.register_buffer("D_O2", torch.tensor(2.0e-5))     # cm²/s
        self.register_buffer("G_RAD", torch.tensor(0.5))       # μM/Gy
        self.register_buffer("OER_MAX", torch.tensor(3.0))
        self.register_buffer("K_OER", torch.tensor(3.0 * 1.3)) # μM

    def compute_oer(self, C):
        """OER(C) = (OER_max·C + K) / (C + K)"""
        C = torch.clamp(C, min=0.0)
        return (self.OER_MAX * C + self.K_OER) / (C + self.K_OER + 1e-8)

    def forward(self, pO2, cap_spacing, met_rate, dose, dose_rate):
        """
        Args:
            pO2:         (B, 1, D, H, W) predicted baseline O₂ tension (mmHg)
            cap_spacing: (B, 1, D, H, W) predicted inter-capillary spacing (μm)
            met_rate:    (B, 1, D, H, W) predicted metabolic rate (μM/s)
            dose:        (B, 1, 1, 1, 1) dose level (Gy) — broadcast
            dose_rate:   (B, 1, 1, 1, 1) dose rate (Gy/s) — broadcast (unused in analytical form but kept for API consistency)

        Returns:
            fmf: (B, 1, D, H, W) FLASH Modifying Factor
        """
        # Convert to concentration (μM)
        C_cap = pO2 * self.alpha

        # Half inter-capillary spacing in cm
        R = cap_spacing * 0.5 * 1e-4

        # Steady-state volume-averaged O₂ (analytical Poisson solution)
        # C_avg_ss = C_cap - m·R²/(8D)
        depletion_metabolic = met_rate * R.pow(2) / (8.0 * self.D_O2)
        C_avg_ss = torch.clamp(C_cap - depletion_metabolic, min=0.0)

        # Midpoint O₂ (for boundary constraint — tumor FMF should be 1)
        C_mid_ss = torch.clamp(C_cap - met_rate * R.pow(2) / (4.0 * self.D_O2), min=0.0)

        # FLASH radiolytic depletion (uniform during short pulse)
        # Only midpoint region depletes significantly (near capillary, diffusion replenishes)
        # Weighted depletion: heavier at midpoint (outer shells have more volume)
        # Approximate: 2/3 of depletion comes from outer half of cylinder
        depletion_flash = self.G_RAD * dose  # total O₂ consumed (μM)

        # Volume-averaged depleted O₂
        # Near capillary (inner 1/3 volume): barely depleted (diffusion)
        # Outer 2/3 volume: fully depleted by g·dose
        C_avg_dep = torch.clamp(C_avg_ss - 0.75 * depletion_flash, min=0.0)

        # Compute OER before and after
        oer_ss = self.compute_oer(C_avg_ss)
        oer_dep = self.compute_oer(C_avg_dep)

        # FMF = OER(depleted) / OER(steady)
        fmf = oer_dep / (oer_ss + 1e-8)
        fmf = torch.clamp(fmf, 0.0, 1.0)

        return fmf


# ── Full FLASHNet Model ──
class FLASHNet(nn.Module):
    """
    Complete FLASHNet: Encoder → Latent Physiology → Physics Layer → FMF

    The encoder learns tissue properties from CT appearance.
    The physics layer computes the biological consequence.
    End-to-end differentiable.
    """

    def __init__(self, in_channels=3, base_filters=32):
        super().__init__()
        self.encoder = PhysiologyEncoder(in_channels, base_filters)
        self.physics = DifferentiableFlashPhysics()

    def forward(self, input_vol, film_scalars, dose_level, dose_rate):
        """
        Args:
            input_vol:   (B, 3, D, H, W) — CT, dose, tissue
            film_scalars: (B, 2) — normalized dose_level, dose_rate
            dose_level:  (B,) — actual dose in Gy
            dose_rate:   (B,) — actual dose rate in Gy/s

        Returns:
            fmf_pred:    (B, 1, D, H, W)
            latent:      dict with pO2, cap_spacing, met_rate maps
        """
        # Encoder: predict tissue physiology
        pO2, cap_spacing, met_rate = self.encoder(input_vol, film_scalars)

        # Reshape scalars for broadcasting
        dose = dose_level.view(-1, 1, 1, 1, 1)
        rate = dose_rate.view(-1, 1, 1, 1, 1)

        # Physics layer: compute FMF from predicted physiology
        fmf_pred = self.physics(pO2, cap_spacing, met_rate, dose, rate)

        latent = {"pO2": pO2, "cap_spacing": cap_spacing, "met_rate": met_rate}
        return fmf_pred, latent


# ══════════════════════════════════════════════════════════════
# LOSS FUNCTION
# ══════════════════════════════════════════════════════════════
class FLASHNetLoss(nn.Module):
    """
    L = λ₁·L_FMF + λ₂·L_boundary + λ₃·L_physio

    L_FMF:      MSE on predicted vs ground-truth FMF
    L_boundary: penalty for FMF ≠ 1 in tumor voxels (tissue class 6)
    L_physio:   soft regularization on predicted tissue parameters
    """

    def __init__(self, lambda_fmf=1.0, lambda_boundary=0.5, lambda_physio=0.1):
        super().__init__()
        self.lambda_fmf = lambda_fmf
        self.lambda_boundary = lambda_boundary
        self.lambda_physio = lambda_physio

    def forward(self, fmf_pred, fmf_target, latent, tissue_input):
        # Primary loss: FMF accuracy
        loss_fmf = F.mse_loss(fmf_pred, fmf_target)

        # Boundary loss: FMF should be 1.0 where tissue is tumor (class 6/11 ≈ 0.545)
        # or air (class 0). tissue_input and fmf_pred are both (B, 1, D, H, W).
        tumor_mask = (tissue_input > 0.5) & (tissue_input < 0.6)  # tissue class 6
        air_mask = tissue_input < 0.05  # tissue class 0
        boundary_mask = (tumor_mask | air_mask).float()  # (B, 1, D, H, W)
        n_boundary = boundary_mask.sum()
        if n_boundary > 0:
            # Penalize deviation from FMF=1 only at boundary voxels
            sq_err = (fmf_pred - 1.0).pow(2) * boundary_mask
            loss_boundary = sq_err.sum() / n_boundary
        else:
            loss_boundary = torch.tensor(0.0, device=fmf_pred.device)

        # Physiology regularization: keep parameters in reasonable ranges
        # pO2 should mostly be 5-50 mmHg (penalize extremes)
        pO2 = latent["pO2"]
        loss_physio = torch.mean(F.relu(pO2 - 55.0)) + torch.mean(F.relu(1.0 - pO2))

        # Total
        loss = (self.lambda_fmf * loss_fmf +
                self.lambda_boundary * loss_boundary +
                self.lambda_physio * loss_physio)

        return loss, {
            "total": loss.item(),
            "fmf": loss_fmf.item(),
            "boundary": loss_boundary.item(),
            "physio": loss_physio.item(),
        }


# ══════════════════════════════════════════════════════════════
# PHASE 7: TRAINING
# ══════════════════════════════════════════════════════════════
def get_patient_ids(processed_dir, fmf_dir):
    """Find patients that have both processed and FMF data."""
    proc_files = set(os.path.splitext(f)[0] for f in os.listdir(processed_dir)
                     if f.endswith(".npz"))
    fmf_files = set(os.path.splitext(f)[0].replace("_fmf", "")
                    for f in os.listdir(fmf_dir) if f.endswith(".npz"))
    common = sorted(proc_files & fmf_files)
    return common


def split_patients(patient_ids, seed=SEED):
    """Patient-level split: train / val / test."""
    rng = random.Random(seed)
    ids = patient_ids.copy()
    rng.shuffle(ids)

    n = len(ids)
    n_train = int(n * TRAIN_RATIO)
    n_val = int(n * VAL_RATIO)

    train_ids = ids[:n_train]
    val_ids = ids[n_train:n_train + n_val]
    test_ids = ids[n_train + n_val:]

    return train_ids, val_ids, test_ids


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    n_batches = 0

    for input_vol, film, target in loader:
        input_vol = input_vol.to(device)
        film = film.to(device)
        target = target.to(device)

        # Extract actual dose/rate from film scalars (de-normalize)
        dose_level = film[:, 0] * 15.0  # (B,)
        dose_rate = film[:, 1] * 500.0  # (B,)

        # Extract tissue channel for boundary loss
        tissue_ch = input_vol[:, 2:3, :, :, :]  # (B, 1, D, H, W)

        optimizer.zero_grad()
        fmf_pred, latent = model(input_vol, film, dose_level, dose_rate)
        loss, loss_dict = criterion(fmf_pred, target, latent, tissue_ch)
        loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss_dict["fmf"]
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_mae = 0
    n_batches = 0

    for input_vol, film, target in loader:
        input_vol = input_vol.to(device)
        film = film.to(device)
        target = target.to(device)

        dose_level = film[:, 0] * 15.0
        dose_rate = film[:, 1] * 500.0
        tissue_ch = input_vol[:, 2:3, :, :, :]

        fmf_pred, latent = model(input_vol, film, dose_level, dose_rate)
        loss, loss_dict = criterion(fmf_pred, target, latent, tissue_ch)

        total_loss += loss_dict["fmf"]
        total_mae += F.l1_loss(fmf_pred, target).item()
        n_batches += 1

    return (total_loss / max(n_batches, 1),
            total_mae / max(n_batches, 1))


def main():
    print(f"\n{'='*60}")
    print(f"  FLASHNet Training Pipeline")
    print(f"  Device: {DEVICE}")
    print(f"  Patch:  {PATCH_SIZE}³")
    print(f"  Batch:  {BATCH_SIZE}")
    print(f"{'='*60}\n")

    # ── Data ──
    patient_ids = get_patient_ids(PROCESSED_DIR, FMF_DIR)
    print(f"  Patients with both processed + FMF data: {len(patient_ids)}")

    train_ids, val_ids, test_ids = split_patients(patient_ids)
    print(f"  Split: {len(train_ids)} train / {len(val_ids)} val / {len(test_ids)} test")

    # Save split for reproducibility
    np.save(os.path.join(SAVE_DIR, "split.npy"),
            {"train": train_ids, "val": val_ids, "test": test_ids},
            allow_pickle=True)

    train_ds = FLASHNetDataset(train_ids, PROCESSED_DIR, FMF_DIR,
                                DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, augment=True)
    val_ds = FLASHNetDataset(val_ids, PROCESSED_DIR, FMF_DIR,
                              DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, augment=False)

    print(f"  Train samples: {len(train_ds)} ({len(train_ids)} pts × {len(DOSE_LEVELS)*len(DOSE_RATES)} configs)")
    print(f"  Val samples:   {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    # ── Model ──
    model = FLASHNet(in_channels=3, base_filters=32).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Model parameters: {n_params:,}")

    # ── Optimizer ──
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5,
                                   patience=7)
    criterion = FLASHNetLoss()

    # ── Training loop ──
    best_val_loss = float("inf")
    patience_counter = 0

    print(f"\n  {'Epoch':<7s}  {'Train':>8s}  {'Val':>8s}  {'MAE':>8s}  {'LR':>10s}  {'Status'}")
    print(f"  {'─'*55}")

    for epoch in range(1, NUM_EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss, val_mae = validate(model, val_loader, criterion, DEVICE)

        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)

        status = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "flashnet_best.pt"))
            status = "★ saved"
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"\n  Early stopping at epoch {epoch} (patience={PATIENCE})")
                break

        print(f"  {epoch:<7d}  {train_loss:>8.5f}  {val_loss:>8.5f}  {val_mae:>8.5f}  {lr:>10.2e}  {status}")

    # ── Final save ──
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "flashnet_final.pt"))

    print(f"\n{'='*60}")
    print(f"  Training complete.")
    print(f"  Best val FMF loss: {best_val_loss:.5f}")
    print(f"  Best model: {os.path.join(SAVE_DIR, 'flashnet_best.pt')}")
    print(f"  Final model: {os.path.join(SAVE_DIR, 'flashnet_final.pt')}")
    print(f"  Split: {os.path.join(SAVE_DIR, 'split.npy')}")
    print(f"{'='*60}")
    print(f"\n  *** SAVE VERSION NOW ***\n")


if __name__ == "__main__":
    main()
