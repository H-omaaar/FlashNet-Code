"""
FLASHNet — Path A: Black-Box Baseline (Full Data, Kaggle T4)
=============================================================
Clean full-data no_physics model for the honest comparison.
Trains on ALL 16 dose/rate configs (same as the main physics model).

Direct FMF regression — no physics layer. This is the accurate
baseline the paper compares the physics variant against.

SAVE VERSION the moment it finishes. Saves:
  flashnet_pathA_blackbox_best.pt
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

# Reproducibility — the paper uses SEED = 42, 43 and 44 (one run each)
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# ══════════════════════════════════════════════════════════════
PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]

PATCH_SIZE = 64
BATCH_SIZE = 2
NUM_EPOCHS = 70
LR = 1e-4
PATIENCE = 14
NUM_WORKERS = 2

# VARIANT selects the reference maps and output names:
#   "main" -> FMF_DIR from 03 ; "HET" -> FMF_DIR from 05 ; "PERT" -> FMF_DIR from 06
VARIANT = "main"
# Output bound of the sigmoid head: FMF in [FMF_LOWER, 1.0]
# (paper: 0.5; bound ablation: 0.35 ~ 1/OER_max)
FMF_LOWER = 0.5
TAG = {"main": "blackbox", "HET": "HET", "PERT": "PERT"}[VARIANT]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# DATASET
# ══════════════════════════════════════════════════════════════
class FLASHNetDataset(Dataset):
    def __init__(self, patient_ids, dose_levels, dose_rates, patch_size, augment=True):
        self.patch_size = patch_size
        self.augment = augment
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
        if len(self._cache) >= 20:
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
        dmax = dose_scaled.max()
        dose_01 = dose_scaled / dmax if dmax > 0 else dose_scaled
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
            z0 = max(0, min(cz-ps//2, D-ps)); y0 = max(0, min(cy-ps//2, H-ps)); x0 = max(0, min(cx-ps//2, W-ps))
            sl = (slice(z0,z0+ps), slice(y0,y0+ps), slice(x0,x0+ps))
            ct_p, dose_p, tis_p, fmf_p = ct_norm[sl], dose_01[sl], tissue_norm[sl], fmf_map[sl]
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
        return (torch.from_numpy(input_vol), torch.from_numpy(film), torch.from_numpy(fmf_p[np.newaxis]))


# ══════════════════════════════════════════════════════════════
# MODEL — black-box (direct FMF regression, no physics)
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

class BlackBoxFLASHNet(nn.Module):
    """Direct FMF regression. FMF constrained to [0.5, 1.0]."""
    def __init__(self, f=32):
        super().__init__()
        self.backbone = UNetBackbone(3, f)
        self.head_fmf = nn.Conv3d(f, 1, 1)
    def forward(self, x, film):
        feat = self.backbone(x, film)
        return torch.sigmoid(self.head_fmf(feat)) * (1.0 - FMF_LOWER) + FMF_LOWER


# ══════════════════════════════════════════════════════════════
# TRAIN / VAL
# ══════════════════════════════════════════════════════════════
def run_epoch(model, loader, opt, device, train=True):
    model.train() if train else model.eval()
    tot, tot_mae, n = 0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, film, target in loader:
            x, film, target = x.to(device), film.to(device), target.to(device)
            if train:
                opt.zero_grad()
            pred = model(x, film)
            loss = F.mse_loss(pred, target)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot += loss.item(); tot_mae += F.l1_loss(pred, target).item(); n += 1
    return tot/max(n,1), tot_mae/max(n,1)


def main():
    print(f"\n{'='*58}")
    print(f"  FLASHNet — Path A: Black-Box Baseline (full data)")
    print(f"  Direct FMF regression, no physics layer")
    print(f"  Device: {DEVICE}  |  Seed: {SEED}")
    print(f"{'='*58}\n")

    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    train_ids, val_ids = split["train"], split["val"]
    print(f"  {len(train_ids)} train / {len(val_ids)} val patients")

    train_ds = FLASHNetDataset(train_ids, DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, augment=True)
    val_ds = FLASHNetDataset(val_ids, DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, augment=False)
    print(f"  {len(train_ds)} train / {len(val_ds)} val samples\n")

    g = torch.Generator(); g.manual_seed(SEED)
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                               pin_memory=True, drop_last=True, generator=g)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = BlackBoxFLASHNet(f=32).to(DEVICE)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=7)

    best = float("inf"); patience = 0
    print(f"  {'Ep':<4s}  {'Train':>9s}  {'Val':>9s}  {'MAE':>9s}  {'LR':>8s}  St")
    print(f"  {'─'*48}")
    for epoch in range(1, NUM_EPOCHS + 1):
        tr, _ = run_epoch(model, train_loader, opt, DEVICE, train=True)
        vl, mae = run_epoch(model, val_loader, opt, DEVICE, train=False)
        sched.step(vl)
        lr = opt.param_groups[0]["lr"]
        st = ""
        if vl < best:
            best = vl; patience = 0
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"flashnet_pathA_{TAG}_seed{SEED}_best.pt"))
            st = "★"
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"\n  Early stop at epoch {epoch}")
                break
        print(f"  {epoch:<4d}  {tr:>9.6f}  {vl:>9.6f}  {mae:>9.6f}  {lr:>8.1e}  {st}")

    with open(os.path.join(SAVE_DIR, f"pathA_{TAG}_seed{SEED}_result.json"), "w") as f:
        json.dump({"best_val": best, "seed": SEED}, f, indent=2)

    print(f"\n{'='*58}")
    print(f"  Path A done. Best Val: {best:.6f}")
    print(f"  Saved: flashnet_pathA_{TAG}_seed{SEED}_best.pt")
    print(f"{'='*58}")
    print(f"\n  *** SAVE VERSION NOW — don't lose this checkpoint ***\n")


if __name__ == "__main__":
    main()
