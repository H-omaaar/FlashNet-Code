"""
FLASHNet — Inference & Metrics Dump v2 (Kaggle T4)
====================================================
Expanded to feed a full publication figure suite:
  - dose-rate sweep (40/100/200/400 Gy/s) at fixed 8 Gy
  - dose-level sweep (2/5/8/12 Gy) at fixed 400 Gy/s
  - speed benchmark (network inference vs PDE solver estimate)
  - per-patient metrics for Bland-Altman / consistency
  - full DVH curves per OAR (not just Dmean)
  - better figure slices (max dosed-voxel count, contour overlays)

Attach BOTH checkpoints + data. Save Version after.
"""

import os, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)
CKPT_BLACKBOX = ""  # REQUIRED: trained Path A (unconstrained) checkpoint (.pt)
CKPT_PHYSICS = ""  # REQUIRED: trained Path B (physics-constrained) checkpoint (.pt)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

DOSE_LEVELS = [2.0, 5.0, 8.0, 12.0]
DOSE_RATES = [40.0, 100.0, 200.0, 400.0]
# Primary config for detailed panels
PRIMARY = ("d8_r400", 8.0, 400.0)
N_SAVE_VOLUMES = 4

PO2_RANGE = (0.0, 60.0); CAP_SPACING_RANGE = (50.0, 600.0); MET_RATE_RANGE = (0.5, 30.0)
TISSUE_NAMES = {0:"air",1:"bone",2:"csf",3:"gray_matter",4:"white_matter",5:"edema",
                6:"tumor",7:"brainstem",8:"optic_struct",9:"eye",10:"lens",11:"other_tissue"}
OAR_CLASSES = {"brainstem":7,"optic_struct":8,"eye":9,"lens":10}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── models (same as before) ──
class FiLMLayer(nn.Module):
    def __init__(s,n,c): super().__init__(); s.fc=nn.Linear(n,c*2)
    def forward(s,x,v):
        g,b=s.fc(v).chunk(2,1); g=g[...,None,None,None]; b=b[...,None,None,None]
        return x*(1+g)+b
class ResBlock3D(nn.Module):
    def __init__(s,ch):
        super().__init__()
        s.c1=nn.Conv3d(ch,ch,3,padding=1); s.n1=nn.InstanceNorm3d(ch)
        s.c2=nn.Conv3d(ch,ch,3,padding=1); s.n2=nn.InstanceNorm3d(ch)
        s.film=FiLMLayer(2,ch); s.act=nn.LeakyReLU(0.2,True)
    def forward(s,x,v):
        r=x; o=s.act(s.n1(s.c1(x))); o=s.n2(s.c2(o)); o=s.film(o,v); return s.act(o+r)
class UNetBackbone(nn.Module):
    def __init__(s,in_ch=3,f=32):
        super().__init__()
        s.enc1=nn.Sequential(nn.Conv3d(in_ch,f,3,padding=1),nn.InstanceNorm3d(f),nn.LeakyReLU(0.2,True))
        s.res1=ResBlock3D(f); s.down1=nn.Conv3d(f,f*2,2,2)
        s.enc2=nn.Sequential(nn.Conv3d(f*2,f*2,3,padding=1),nn.InstanceNorm3d(f*2),nn.LeakyReLU(0.2,True))
        s.res2=ResBlock3D(f*2); s.down2=nn.Conv3d(f*2,f*4,2,2)
        s.enc3=nn.Sequential(nn.Conv3d(f*4,f*4,3,padding=1),nn.InstanceNorm3d(f*4),nn.LeakyReLU(0.2,True))
        s.res3=ResBlock3D(f*4); s.down3=nn.Conv3d(f*4,f*8,2,2)
        s.bottleneck=ResBlock3D(f*8)
        s.up3=nn.ConvTranspose3d(f*8,f*4,2,2); s.dec3=ResBlock3D(f*4)
        s.up2=nn.ConvTranspose3d(f*4,f*2,2,2); s.dec2=ResBlock3D(f*2)
        s.up1=nn.ConvTranspose3d(f*2,f,2,2); s.dec1=ResBlock3D(f)
    def forward(s,x,v):
        e1=s.res1(s.enc1(x),v); d1=s.down1(e1)
        e2=s.res2(s.enc2(d1),v); d2=s.down2(e2)
        e3=s.res3(s.enc3(d2),v); d3=s.down3(e3)
        b=s.bottleneck(d3,v)
        u3=s.up3(b)
        if u3.shape!=e3.shape: u3=F.pad(u3,[0,e3.shape[4]-u3.shape[4],0,e3.shape[3]-u3.shape[3],0,e3.shape[2]-u3.shape[2]])
        u3=s.dec3(u3+e3,v)
        u2=s.up2(u3)
        if u2.shape!=e2.shape: u2=F.pad(u2,[0,e2.shape[4]-u2.shape[4],0,e2.shape[3]-u2.shape[3],0,e2.shape[2]-u2.shape[2]])
        u2=s.dec2(u2+e2,v)
        u1=s.up1(u2)
        if u1.shape!=e1.shape: u1=F.pad(u1,[0,e1.shape[4]-u1.shape[4],0,e1.shape[3]-u1.shape[3],0,e1.shape[2]-u1.shape[2]])
        return s.dec1(u1+e1,v)
class FlashPhysics(nn.Module):
    def __init__(s):
        super().__init__()
        for n,v in [("alpha",1.3),("D_O2",2e-5),("G_RAD",0.5),("OER_MAX",3.0),("K_OER",3.9)]:
            s.register_buffer(n,torch.tensor(v))
    def oer(s,C): C=torch.clamp(C,min=0.); return (s.OER_MAX*C+s.K_OER)/(C+s.K_OER+1e-8)
    def forward(s,pO2,cap,met,dose):
        C_cap=pO2*s.alpha; R=cap*0.5*1e-4
        C_ss=torch.clamp(C_cap-met*R.pow(2)/(8*s.D_O2),min=0.)
        C_dep=torch.clamp(C_ss-0.75*s.G_RAD*dose,min=0.)
        return torch.clamp(s.oer(C_dep)/(s.oer(C_ss)+1e-8),0.,1.)
class PhysicsFLASHNet(nn.Module):
    def __init__(s,f=32):
        super().__init__(); s.backbone=UNetBackbone(3,f)
        s.head_pO2=nn.Conv3d(f,1,1); s.head_cap=nn.Conv3d(f,1,1); s.head_met=nn.Conv3d(f,1,1)
        s.physics=FlashPhysics()
    def forward(s,x,film,dl):
        ft=s.backbone(x,film)
        pO2=torch.sigmoid(s.head_pO2(ft))*(PO2_RANGE[1]-PO2_RANGE[0])+PO2_RANGE[0]
        cap=torch.sigmoid(s.head_cap(ft))*(CAP_SPACING_RANGE[1]-CAP_SPACING_RANGE[0])+CAP_SPACING_RANGE[0]
        met=torch.sigmoid(s.head_met(ft))*(MET_RATE_RANGE[1]-MET_RATE_RANGE[0])+MET_RATE_RANGE[0]
        return s.physics(pO2,cap,met,dl.view(-1,1,1,1,1)), pO2
class BlackBoxFLASHNet(nn.Module):
    def __init__(s,f=32):
        super().__init__(); s.backbone=UNetBackbone(3,f); s.head_fmf=nn.Conv3d(f,1,1)
    def forward(s,x,film): return torch.sigmoid(s.head_fmf(s.backbone(x,film)))*0.5+0.5

def load_ckpt(model,path):
    st=torch.load(path,map_location=DEVICE); rm={}
    for k,v in st.items():
        nk=k
        if nk.startswith("encoder.head_"): nk=nk[len("encoder."):]
        elif nk.startswith("encoder."): nk="backbone."+nk[len("encoder."):]
        nk=nk.replace(".conv1.",".c1.").replace(".conv2.",".c2.")
        rm[nk]=v
    model.load_state_dict(rm,strict=False); model.eval(); return model

def pad16(a,cval=0):
    D,H,W=a.shape
    pD=((D//16+1)*16-D) if D%16 else 0; pH=((H//16+1)*16-H) if H%16 else 0; pW=((W//16+1)*16-W) if W%16 else 0
    return np.pad(a,[(0,pD),(0,pH),(0,pW)],constant_values=cval)

def load_patient(pid,dose_level,dose_rate,cfg):
    proc=np.load(os.path.join(PROCESSED_DIR,f"{pid}.npz"),allow_pickle=True)
    fmf=np.load(os.path.join(FMF_DIR,f"{pid}_fmf.npz"),allow_pickle=True)
    ct=proc["ct"].astype(np.float32); tissue=proc["tissue_map"].astype(np.int64)
    dose_norm=fmf["dose_normalized"].astype(np.float32); fmf_gt=fmf[cfg].astype(np.float32)
    dose_scaled=dose_norm*dose_level
    ct_norm=np.clip((ct+1024.)/4095.,0,1)
    dmax=dose_scaled.max(); dose_01=dose_scaled/dmax if dmax>0 else dose_scaled
    tissue_norm=tissue.astype(np.float32)/11.
    inp=np.stack([pad16(ct_norm),pad16(dose_01),pad16(tissue_norm)],0)[None]
    film=np.array([[dose_level/15.,dose_rate/500.]],dtype=np.float32)
    return (torch.from_numpy(inp),torch.from_numpy(film),
            pad16(tissue.astype(np.float32)).astype(np.int64),
            pad16(dose_scaled),pad16(fmf_gt,1.0),pad16(ct))


@torch.no_grad()
def main():
    print("\nFLASHNet inference dump v2\n")
    bb=load_ckpt(BlackBoxFLASHNet(32).to(DEVICE),CKPT_BLACKBOX)
    phys=load_ckpt(PhysicsFLASHNet(32).to(DEVICE),CKPT_PHYSICS)
    split=np.load(SPLIT_PATH,allow_pickle=True).item(); test_ids=split["test"]
    print(f"  {len(test_ids)} test patients\n")

    fmf_ranges={"easy":(0.95,1.01),"moderate":(0.85,0.95),"high":(0.0,0.85)}

    # ============ (1) DOSE-LEVEL sweep @ 400 Gy/s ============
    # ============ (2) DOSE-RATE  sweep @ 8 Gy ===============
    all_configs = [(f"d{dl:.0f}_r400", dl, 400.0) for dl in DOSE_LEVELS] + \
                  [(f"d8_r{dr:.0f}", 8.0, dr) for dr in DOSE_RATES if dr != 400.0]
    all_configs = list(dict.fromkeys(all_configs))  # dedup

    metrics={"blackbox":{}, "physics":{}}
    per_patient={"blackbox":{}, "physics":{}}  # for Bland-Altman/consistency

    for cfg,dl,dr in all_configs:
        for mdl in ("blackbox","physics"):
            metrics[mdl][cfg]={"mae":[],"rmse":[],"gamma":[],
                               "mae_range":{r:[] for r in fmf_ranges},
                               "mae_tissue":{t:[] for t in TISSUE_NAMES.values()},
                               "fed_dvh":{o:[] for o in OAR_CLASSES},
                               "scatter_p":[],"scatter_g":[]}
            per_patient[mdl][cfg]=[]

        for pid in test_ids:
            try: inp,film,tis,dose,gt,ct=load_patient(pid,dl,dr,cfg)
            except: continue
            inp=inp.to(DEVICE); film=film.to(DEVICE); dlt=film[:,0]*15.
            pbb=bb(inp,film)[0,0].cpu().numpy()
            pph,_=phys(inp,film,dlt); pph=pph[0,0].cpu().numpy()
            valid=(dose>0.5)&(tis!=0)
            if valid.sum()<50: continue
            for mdl,pred in (("blackbox",pbb),("physics",pph)):
                m=metrics[mdl][cfg]; err=np.abs(pred-gt)
                pat_mae=float(err[valid].mean())
                m["mae"].append(pat_mae)
                m["rmse"].append(float(np.sqrt(((pred-gt)**2)[valid].mean())))
                m["gamma"].append(float(((err<=0.02)&valid).sum()/valid.sum()*100))
                per_patient[mdl][cfg].append({"pid":pid,"mae":pat_mae,
                    "gt_mean":float(gt[valid].mean()),"pred_mean":float(pred[valid].mean())})
                for r,(lo,hi) in fmf_ranges.items():
                    rm=valid&(gt>=lo)&(gt<hi)
                    if rm.sum()>10: m["mae_range"][r].append(float(err[rm].mean()))
                for tc,tn in TISSUE_NAMES.items():
                    tm=valid&(tis==tc)
                    if tm.sum()>10: m["mae_tissue"][tn].append(float(err[tm].mean()))
                for oar,oc in OAR_CLASSES.items():
                    om=(tis==oc)
                    if om.sum()>10:
                        conv=dose[om]; flash=dose[om]*gt[om]; flash_p=dose[om]*pred[om]
                        m["fed_dvh"][oar].append({"conv_dmean":float(conv.mean()),
                            "flash_dmean_gt":float(flash.mean()),"flash_dmean_pred":float(flash_p.mean())})
                idx=np.where(valid)
                if len(idx[0])>400:
                    sel=np.random.choice(len(idx[0]),400,replace=False)
                    m["scatter_p"].extend(pred[idx][sel].tolist())
                    m["scatter_g"].extend(gt[idx][sel].tolist())
        print(f"  {cfg}: done")

    # ============ (3) SPEED BENCHMARK ============
    print("\n  Speed benchmark...")
    inp,film,tis,dose,gt,ct=load_patient(test_ids[0],8.0,400.0,"d8_r400")
    inp=inp.to(DEVICE); film=film.to(DEVICE); dlt=film[:,0]*15.
    # warmup
    for _ in range(3): _=bb(inp,film)
    if DEVICE.type=="cuda": torch.cuda.synchronize()
    t0=time.time()
    for _ in range(20): _=bb(inp,film)
    if DEVICE.type=="cuda": torch.cuda.synchronize()
    bb_time=(time.time()-t0)/20
    t0=time.time()
    for _ in range(20): _=phys(inp,film,dlt)
    if DEVICE.type=="cuda": torch.cuda.synchronize()
    ph_time=(time.time()-t0)/20
    n_voxels=int((dose>0.5).sum())
    # PDE solver estimate: ~cost per voxel from Phase 1B (empirical ~3 min/patient for full solve)
    pde_time_est=180.0  # seconds/patient (from Phase 1B runtime)
    speed={"blackbox_s":bb_time,"physics_s":ph_time,"pde_est_s":pde_time_est,
           "speedup_bb":pde_time_est/bb_time,"speedup_ph":pde_time_est/ph_time,
           "n_voxels":n_voxels}
    print(f"    BB inference: {bb_time*1000:.1f} ms | PDE est: {pde_time_est:.0f} s | speedup: {pde_time_est/bb_time:.0f}x")

    # ============ (4) BETTER FIGURE SLICES ============
    print("\n  Saving figure volumes (best slices)...")
    saved={}
    # pick patients with the most dosed voxels at 8Gy for clean slices
    patient_dose_counts=[]
    for pid in test_ids:
        try: inp,film,tis,dose,gt,ct=load_patient(pid,8.0,400.0,"d8_r400")
        except: continue
        patient_dose_counts.append((pid,int((dose>0.5).sum())))
    patient_dose_counts.sort(key=lambda x:-x[1])
    best_pids=[p for p,_ in patient_dose_counts[:N_SAVE_VOLUMES]]

    for pid in best_pids:
        inp,film,tis,dose,gt,ct=load_patient(pid,8.0,400.0,"d8_r400")
        inp=inp.to(DEVICE); film=film.to(DEVICE); dlt=film[:,0]*15.
        pbb=bb(inp,film)[0,0].cpu().numpy()
        pph,po2=phys(inp,film,dlt); pph=pph[0,0].cpu().numpy(); po2=po2[0,0].cpu().numpy()
        # pick slice with MOST dosed voxels (not sum) for a clean field
        zc=int(np.argmax([(dose[z]>0.5).sum() for z in range(dose.shape[0])]))
        saved[pid]={"ct":ct[zc],"dose":dose[zc],"tissue":tis[zc],
                    "fmf_gt":gt[zc],"fmf_bb":pbb[zc],"fmf_ph":pph[zc],"po2":po2[zc]}
    print(f"    saved {len(saved)} patients")

    # ============ SAVE ============
    def agg(l): return {"mean":float(np.mean(l)),"std":float(np.std(l))} if l else None
    summary={}
    for mdl in ("blackbox","physics"):
        summary[mdl]={}
        for cfg,_,_ in all_configs:
            m=metrics[mdl][cfg]
            summary[mdl][cfg]={"mae":agg(m["mae"]),"rmse":agg(m["rmse"]),"gamma":agg(m["gamma"]),
                "mae_range":{r:agg(v) for r,v in m["mae_range"].items()},
                "mae_tissue":{t:agg(v) for t,v in m["mae_tissue"].items() if v}}

    out={"summary":summary,"speed":speed,
         "configs":all_configs,"dose_levels":DOSE_LEVELS,"dose_rates":DOSE_RATES,
         "per_patient":per_patient,
         "fed_dvh":{mdl:{c:metrics[mdl][c]["fed_dvh"] for c,_,_ in all_configs} for mdl in ("blackbox","physics")},
         "scatter":{mdl:{c:{"pred":metrics[mdl][c]["scatter_p"][:3000],
                            "gt":metrics[mdl][c]["scatter_g"][:3000]} for c,_,_ in all_configs}
                    for mdl in ("blackbox","physics")}}
    with open(os.path.join(SAVE_DIR,"flashnet_metrics_v2.json"),"w") as f:
        json.dump(out,f,indent=2,default=str)
    np.savez_compressed(os.path.join(SAVE_DIR,"flashnet_figure_volumes_v2.npz"),
                        **{f"{p}__{k}":v for p,d in saved.items() for k,v in d.items()})
    print("\n  Saved: flashnet_metrics_v2.json + flashnet_figure_volumes_v2.npz")
    print("  *** SAVE VERSION NOW ***\n")


if __name__=="__main__":
    main()
