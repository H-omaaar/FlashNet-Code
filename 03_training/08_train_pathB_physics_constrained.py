"""
FLASHNet — Path B: Partial Physiology Supervision (Kaggle T4)
==============================================================
Fixes the identifiability problem WITHOUT circularity.

The physics equation is underdetermined: many (pO2, spacing, met)
combos give the same FMF. So we anchor pO2 — but ONLY in a subset
of reference tissues. The held-out tissues stay unsupervised.

  SUPERVISED tissues (anchored):   csf, bone, gray_matter, white_matter
  HELD-OUT tissues (never told):   tumor, brainstem, optic, lens, eye

The scientific claim becomes a TRANSFER result:
  "Given physiological anchors in reference tissues, does the
   physics-constrained encoder infer correct oxygenation in
   tissues it was NEVER supervised on?"

If held-out tissues validate → strong interpretability paper.
If they collapse → bottleneck is unrecoverable, fall to Path A.

Run this, then run the validation script on held-out tissues only.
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
# CONFIG
# ══════════════════════════════════════════════════════════════
PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]

PATCH_SIZE = 64
BATCH_SIZE = 2
NUM_EPOCHS = 80
LR = 1e-4
PATIENCE = 15
NUM_WORKERS = 2

# Weak supervision weight — modest so FMF accuracy stays primary
LAMBDA_PHYSIO_SUP = 0.3   # weight of the partial pO2 anchor loss (set 0.0 for no latent supervision)

# VARIANT selects the reference maps and output names:
#   "main" -> FMF_DIR from 03 ; "HET" -> FMF_DIR from 05 ; "PERT" -> FMF_DIR from 06
VARIANT = "main"
TAG = {"main": "", "HET": "_HET", "PERT": "_PERT"}[VARIANT]

PO2_RANGE = (0.0, 60.0)
CAP_SPACING_RANGE = (50.0, 600.0)
MET_RATE_RANGE = (0.5, 30.0)

# ── Tissue physiology reference (pO2 mmHg) — same as ground-truth PDE ──
# Must equal the pO2_cap column of the physiology table in 03_generate_fmf_reference.py
REFERENCE_PO2 = {
    1: 20.0,   # bone
    2: 40.0,   # csf
    3: 35.0,   # gray_matter
    4: 25.0,   # white_matter
    5: 20.0,   # edema
    6: 8.0,    # tumor
    7: 30.0,   # brainstem
    8: 30.0,   # optic_struct
    9: 25.0,   # eye
    10: 5.0,   # lens
}

# ── THE KEY SPLIT ──
# Only these tissue classes get pO2 supervision:
SUPERVISED_TISSUES = [2, 3, 4, 1]   # csf, gray_matter, white_matter, bone
# These are NEVER supervised — used to test transfer:
HELDOUT_TISSUES = [6, 7, 8, 9, 10]  # tumor, brainstem, optic, eye, lens

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ══════════════════════════════════════════════════════════════
# DATASET — returns tissue class map (integer) for supervision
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
            ct_p, dose_p, tis_p = ct_norm[sl], dose_01[sl], tissue_norm[sl]
            fmf_p = fmf_map[sl]
            tclass_p = tissue[sl].astype(np.int64)
        else:
            pad = [(0, max(0, ps-D)), (0, max(0, ps-H)), (0, max(0, ps-W))]
            ct_p = np.pad(ct_norm, pad)[:ps,:ps,:ps]
            dose_p = np.pad(dose_01, pad)[:ps,:ps,:ps]
            tis_p = np.pad(tissue_norm, pad)[:ps,:ps,:ps]
            fmf_p = np.pad(fmf_map, pad, constant_values=1.0)[:ps,:ps,:ps]
            tclass_p = np.pad(tissue, pad)[:ps,:ps,:ps].astype(np.int64)

        if self.augment:
            if random.random() > 0.5:
                ct_p=np.flip(ct_p,2).copy(); dose_p=np.flip(dose_p,2).copy()
                tis_p=np.flip(tis_p,2).copy(); fmf_p=np.flip(fmf_p,2).copy(); tclass_p=np.flip(tclass_p,2).copy()
            if random.random() > 0.5:
                ct_p=np.flip(ct_p,1).copy(); dose_p=np.flip(dose_p,1).copy()
                tis_p=np.flip(tis_p,1).copy(); fmf_p=np.flip(fmf_p,1).copy(); tclass_p=np.flip(tclass_p,1).copy()

        input_vol = np.stack([ct_p, dose_p, tis_p], axis=0)
        film = np.array([dose_level/15.0, dose_rate/500.0], dtype=np.float32)
        return (torch.from_numpy(input_vol), torch.from_numpy(film),
                torch.from_numpy(fmf_p[np.newaxis]), torch.from_numpy(tclass_p))


# ══════════════════════════════════════════════════════════════
# MODEL (physics variant)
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

class FLASHNet(nn.Module):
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
        dose = dose_level.view(-1, 1, 1, 1, 1)
        fmf = self.physics(pO2, cap, met, dose)
        return fmf, pO2


# ══════════════════════════════════════════════════════════════
# LOSS — FMF + PARTIAL pO2 supervision (supervised tissues only)
# ══════════════════════════════════════════════════════════════
# Precompute a lookup tensor: tissue class → reference pO2 (or -1 if not supervised)
def build_po2_target_lookup():
    lut = torch.full((12,), -1.0)  # -1 = not supervised
    for tc in SUPERVISED_TISSUES:
        lut[tc] = REFERENCE_PO2[tc]
    return lut


def compute_loss(fmf_pred, fmf_target, pO2_pred, tclass, po2_lut):
    # Primary: FMF accuracy
    loss_fmf = F.mse_loss(fmf_pred, fmf_target)

    # Partial pO2 supervision: only on SUPERVISED_TISSUES voxels
    # tclass: (B, D, H, W) integer. pO2_pred: (B,1,D,H,W)
    po2_ref = po2_lut[tclass.clamp(0, 11)]  # (B,D,H,W), -1 where unsupervised
    sup_mask = (po2_ref >= 0).float().unsqueeze(1)  # (B,1,D,H,W)
    n_sup = sup_mask.sum()
    if n_sup > 0:
        po2_ref = po2_ref.unsqueeze(1)  # (B,1,D,H,W)
        # Normalize pO2 to [0,1] scale for stable loss
        sq = ((pO2_pred - po2_ref) / 60.0).pow(2) * sup_mask
        loss_sup = sq.sum() / n_sup
    else:
        loss_sup = torch.tensor(0.0, device=fmf_pred.device)

    loss = loss_fmf + LAMBDA_PHYSIO_SUP * loss_sup
    return loss, loss_fmf.item(), loss_sup.item()


# ══════════════════════════════════════════════════════════════
# TRAIN / VAL
# ══════════════════════════════════════════════════════════════
def run_epoch(model, loader, opt, po2_lut, device, train=True):
    model.train() if train else model.eval()
    tot_fmf, tot_sup, tot_mae, n = 0, 0, 0, 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for x, film, target, tclass in loader:
            x, film, target, tclass = x.to(device), film.to(device), target.to(device), tclass.to(device)
            dose_level = film[:, 0] * 15.0
            if train:
                opt.zero_grad()
            fmf_pred, pO2_pred = model(x, film, dose_level)
            loss, l_fmf, l_sup = compute_loss(fmf_pred, target, pO2_pred, tclass, po2_lut)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            tot_fmf += l_fmf; tot_sup += l_sup
            tot_mae += F.l1_loss(fmf_pred, target).item(); n += 1
    return tot_fmf/max(n,1), tot_sup/max(n,1), tot_mae/max(n,1)


def main():
    print(f"\n{'='*62}")
    print(f"  FLASHNet — Path B: Partial Physiology Supervision")
    print(f"  Supervised tissues: {SUPERVISED_TISSUES} (csf, gm, wm, bone)")
    print(f"  Held-out (test):    {HELDOUT_TISSUES} (tumor, brainstem, optic, eye, lens)")
    print(f"  Physio sup weight:  {LAMBDA_PHYSIO_SUP}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*62}\n")

    split = np.load(SPLIT_PATH, allow_pickle=True).item()
    train_ids, val_ids = split["train"], split["val"]
    print(f"  {len(train_ids)} train / {len(val_ids)} val patients\n")

    train_ds = FLASHNetDataset(train_ids, DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, augment=True)
    val_ds = FLASHNetDataset(val_ids, DOSE_LEVELS, DOSE_RATES, PATCH_SIZE, augment=False)
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)

    model = FLASHNet(f=32).to(DEVICE)
    po2_lut = build_po2_target_lookup().to(DEVICE)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=7)

    best = float("inf"); patience = 0
    print(f"  {'Ep':<4s}  {'FMF':>8s}  {'Sup':>8s}  {'ValFMF':>8s}  {'MAE':>8s}  {'LR':>8s}  St")
    print(f"  {'─'*56}")
    for epoch in range(1, NUM_EPOCHS + 1):
        tr_fmf, tr_sup, _ = run_epoch(model, train_loader, opt, po2_lut, DEVICE, train=True)
        vl_fmf, vl_sup, vl_mae = run_epoch(model, val_loader, opt, po2_lut, DEVICE, train=False)
        sched.step(vl_fmf)
        lr = opt.param_groups[0]["lr"]
        st = ""
        if vl_fmf < best:
            best = vl_fmf; patience = 0
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"flashnet_pathB{TAG}_seed{SEED}_best.pt"))
            st = "★"
        else:
            patience += 1
            if patience >= PATIENCE:
                print(f"\n  Early stop at epoch {epoch}")
                break
        print(f"  {epoch:<4d}  {tr_fmf:>8.5f}  {tr_sup:>8.5f}  {vl_fmf:>8.5f}  {vl_mae:>8.5f}  {lr:>8.1e}  {st}")

    print(f"\n{'='*62}")
    print(f"  Path B training done. Best Val FMF: {best:.5f}")
    print(f"  Saved: flashnet_pathB{TAG}_seed{SEED}_best.pt")
    print(f"{'='*62}")
    print(f"\n  NEXT: run physiology validation on this checkpoint,")
    print(f"        scoring ONLY the held-out tissues {HELDOUT_TISSUES}.")
    print(f"\n  *** SAVE VERSION NOW ***\n")


if __name__ == "__main__":
    main()
