"""
FLASHNet — Experiment B (Reviewer Comment 11)
==============================================
Perturbed reference model — robustness to reference-model choice.

The reviewer notes the entire evaluation rests on ONE instantiation of the
oxygen-depletion PDE with a fixed parameter set. This script regenerates the
FMF ground truth under a SECOND, independently perturbed parameterization of
the same physics, retrains both models, and checks whether the Path A > Path B
ranking is stable. If it is, the conclusion does not depend on the exact
reference constants.

Perturbations (a distinct but physically plausible operating point):
  G_RAD  : 0.50  -> 0.65   (radiolytic oxygen yield per Gy, +30%)
  OER_MAX: 3.00  -> 2.80
  K_OER  : 3.90  -> 4.30   (= 3.0*ALPHA in main; here set directly)
  D_O2   : 2.0e-5 -> 1.7e-5 (diffusion coefficient, -15%)
These shift the depletion magnitude and the OER curve shape without changing
the model family, so the reference maps differ meaningfully in the high-sparing
regime while remaining a legitimate oxygen-depletion model.

Output: perturbed FMF dataset (pert_fmf_maps), same 16 configs, per-tissue-class
physiology (as in the main study). Then retrain BOTH models and re-evaluate.

Run on CPU (local or Kaggle), same as Phase 1B.
"""

import os
import numpy as np
from tqdm.auto import tqdm

INPUT_DIR = ""  # REQUIRED: input folder (see README for which step produces it)
OUTPUT_DIR = ""  # REQUIRED: output folder written by this script

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]
N_PATIENTS = None

# ── PERTURBED physics constants ──
ALPHA = 1.3
D_O2 = 1.7e-5      # was 2.0e-5
K_M = 0.5 * ALPHA
G_RAD = 0.65       # was 0.50
OER_MAX = 2.80     # was 3.00
K_OER = 4.30       # was 3.0*ALPHA = 3.90

# per-tissue-class physiology (unchanged from main study)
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
    C_cap=pO2_cap*ALPHA; R=cap_half_um*1e-4; dr=R/n_r
    r=np.linspace(dr/2,R,n_r); dt=0.3*dr**2/D_O2
    inv_dr2=1.0/dr**2; inv_2dr_r=1.0/(2*dr*r[1:-1])
    C=np.full(n_r,C_cap)
    for it in range(10000):
        Co=C
        lap=(C[2:]-2*C[1:-1]+C[:-2])*inv_dr2
        grad=(C[2:]-C[:-2])*inv_2dr_r
        metab=met*C[1:-1]/(C[1:-1]+K_M)
        Cn=C.copy(); Cn[1:-1]=C[1:-1]+dt*(D_O2*(lap+grad)-metab); Cn[0]=C_cap; Cn[-1]=Cn[-2]
        C=np.maximum(Cn,0.0)
        if it>200 and np.max(np.abs(C-Co))<1e-4: break
    w=r*dr; C_ss=float(np.sum(C*w)/np.sum(w))
    if dose<=0 or dose_rate<=0: return (C_ss,C_ss)
    pulse=dose/dose_rate; dtf=min(dt,pulse/200)
    if dtf<=0: return (C_ss,C_ss)
    ns=max(int(np.ceil(pulse/dtf)),50); dtf=pulse/ns
    Ci=C.copy()
    for _ in range(ns):
        lap=(Ci[2:]-2*Ci[1:-1]+Ci[:-2])*inv_dr2
        grad=(Ci[2:]-Ci[:-2])*inv_2dr_r
        metab=met*Ci[1:-1]/(Ci[1:-1]+K_M)
        Cn=Ci.copy(); Cn[1:-1]=Ci[1:-1]+dtf*(D_O2*(lap+grad)-metab-G_RAD*dose_rate); Cn[0]=C_cap; Cn[-1]=Cn[-2]
        Ci=np.maximum(Cn,0.0)
    C_dep=float(np.sum(Ci*w)/np.sum(w))
    return (C_ss,C_dep)

def generate_fmf(dose_gy, tissue_map, dose_rate, thr=0.5):
    shape=dose_gy.shape; fmf=np.ones(shape,np.float32)
    dmask=dose_gy>=thr
    if not dmask.any(): return fmf
    for tc in np.unique(tissue_map):
        tc=int(tc)
        if tc not in TISSUE_PHYSIOLOGY: continue
        pO2b,caps,met=TISSUE_PHYSIOLOGY[tc]
        if tc in (0,2,6) or caps<=0 or pO2b<=0: continue
        vm=(tissue_map==tc)&dmask
        if not vm.any(): continue
        doses=dose_gy[vm]
        dmin,dmax=max(thr,doses.min()),doses.max()
        bins=np.arange(dmin,dmax+0.5,0.5)
        if len(bins)<2: bins=np.array([dmin,dmax+0.01])
        dig=np.clip(np.digitize(doses,bins)-1,0,len(bins)-1)
        look={}
        for bi in np.unique(dig):
            bd=bins[min(int(bi),len(bins)-1)]
            css,cdep=solve_flash_1d(pO2b,caps/2,met,dose_rate,bd)
            look[int(bi)]=compute_fmf(css,cdep)
        fmf[vm]=np.array([look.get(int(b),1.0) for b in dig],np.float32)
    return fmf

def process(npz_path,out_dir):
    pid=os.path.splitext(os.path.basename(npz_path))[0]
    out=os.path.join(out_dir,f"{pid}_fmf.npz")
    if os.path.exists(out): return "skip"
    d=np.load(npz_path,allow_pickle=True)
    dose=d["dose_gy"]; tissue=d["tissue_map"]
    n_frac=int(d["n_fractions"]) if "n_fractions" in d else 30
    dmax=float(dose.max())
    if dmax<0.1: return "fail"
    dnorm=dose/dmax
    save={"tissue_map":tissue,"dose_normalized":dnorm,
          "dose_per_fraction_gy":dose/max(n_frac,1)}
    for dl in DOSE_LEVELS:
        ds=dnorm*dl
        for dr in DOSE_RATES:
            save[f"d{dl:.0f}_r{dr:.0f}"]=generate_fmf(ds,tissue,dr)
    os.makedirs(out_dir,exist_ok=True)
    np.savez_compressed(out,**save)
    return "ok"

if __name__=="__main__":
    import time as _time
    files=sorted(f for f in os.listdir(INPUT_DIR) if f.endswith(".npz"))
    if N_PATIENTS: files=files[:N_PATIENTS]
    os.makedirs(OUTPUT_DIR,exist_ok=True)
    print("Experiment B: perturbed reference model",flush=True)
    print(f"  G_RAD=0.65 OER_MAX=2.80 K_OER=4.30 D_O2=1.7e-5",flush=True)
    print(f"  Patients: {len(files)}  ->  {OUTPUT_DIR}\n",flush=True)
    ok=skip=fail=0
    for k,f in enumerate(files):
        pid=f[:-4]; out=os.path.join(OUTPUT_DIR,f"{pid}_fmf.npz")
        if os.path.exists(out): skip+=1; continue
        t0=_time.time()
        try: r=process(os.path.join(INPUT_DIR,f),OUTPUT_DIR)
        except Exception as e:
            print(f"[{k+1}/{len(files)}] {pid} FAILED: {e}",flush=True); fail+=1; continue
        dt=_time.time()-t0
        if r=="ok": ok+=1; print(f"[{k+1}/{len(files)}] {pid} ok ({dt:.0f}s)",flush=True)
        else: fail+=1; print(f"[{k+1}/{len(files)}] {pid} {r} ({dt:.0f}s)",flush=True)
    print(f"\nDone. generated={ok} skipped={skip} failed={fail}",flush=True)
    print("Next: retrain Path A and Path B on pert_fmf_maps, re-evaluate,",flush=True)
    print("and confirm the Path A vs Path B ranking matches the main result.",flush=True)
