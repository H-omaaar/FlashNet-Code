"""
USAGE: evaluates the Path A / Path B models trained on a robustness variant.
  Heterogeneous GT: FMF_DIR = maps from 05, CKPT_A/CKPT_B = HET checkpoints (output flashnet_expA_eval.json)
  Perturbed GT:     FMF_DIR = maps from 06, CKPT_A/CKPT_B = PERT checkpoints (rename the output to flashnet_expB_eval.json)

FLASHNet — Experiment A Evaluation (Reviewer Comment 1c)
=========================================================
Evaluates the two HET-trained models on the voxel-heterogeneous test set
and reports the Path A vs Path B per-patient MAE comparison, so the result
can be compared directly with the main (per-class) study.

Attach: flash-net (processed), good-168 (het_fmf_maps), and the two HET
checkpoint datasets. Update the two CKPT paths below.

Outputs flashnet_expA_eval.json and prints the paired Wilcoxon result.
"""
import os, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats

PROCESSED_DIR = ""  # REQUIRED: folder of processed patient volumes <pid>.npz written by 02_extract_and_classify.py
FMF_DIR = ""  # REQUIRED: folder of reference FMF maps <pid>_fmf.npz (03_generate_fmf_reference.py, or 05/06 for the robustness variants)
SPLIT_PATH = ""  # REQUIRED: split.npy with the fixed train/val/test patient split (written by the first training run)
# >>> update these two to wherever the HET checkpoints were saved <<<
CKPT_A = ""  # REQUIRED: trained Path A checkpoint (.pt)
CKPT_B = ""  # REQUIRED: trained Path B checkpoint (.pt)
SAVE_DIR = ""  # REQUIRED: folder for checkpoints, logs and JSON results

DOSE_LEVELS=[2.0,5.0,8.0,12.0]; DOSE_RATES=[40.0,100.0,200.0,400.0]
EVAL_CONFIGS=[("d2_r400",2.0,400.0),("d5_r400",5.0,400.0),("d8_r400",8.0,400.0),("d12_r400",12.0,400.0)]
PO2_RANGE=(0.,60.); CAP_RANGE=(50.,600.); MET_RANGE=(0.5,30.)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")

class FiLMLayer(nn.Module):
    def __init__(s,n,c): super().__init__(); s.fc=nn.Linear(n,c*2)
    def forward(s,x,v):
        g,b=s.fc(v).chunk(2,1); g=g[...,None,None,None]; b=b[...,None,None,None]; return x*(1+g)+b
class ResBlock3D(nn.Module):
    def __init__(s,ch):
        super().__init__(); s.c1=nn.Conv3d(ch,ch,3,padding=1); s.n1=nn.InstanceNorm3d(ch)
        s.c2=nn.Conv3d(ch,ch,3,padding=1); s.n2=nn.InstanceNorm3d(ch); s.film=FiLMLayer(2,ch); s.act=nn.LeakyReLU(0.2,True)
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
        for n,v in [("alpha",1.3),("D_O2",2e-5),("G_RAD",0.5),("OER_MAX",3.0),("K_OER",3.9)]: s.register_buffer(n,torch.tensor(v))
    def oer(s,C): C=torch.clamp(C,min=0.); return (s.OER_MAX*C+s.K_OER)/(C+s.K_OER+1e-8)
    def forward(s,pO2,cap,met,dose):
        C_cap=pO2*s.alpha; R=cap*0.5*1e-4
        C_ss=torch.clamp(C_cap-met*R.pow(2)/(8*s.D_O2),min=0.)
        C_dep=torch.clamp(C_ss-0.75*s.G_RAD*dose,min=0.)
        return torch.clamp(s.oer(C_dep)/(s.oer(C_ss)+1e-8),0.,1.)
class PhysicsFLASHNet(nn.Module):
    def __init__(s,f=32):
        super().__init__(); s.backbone=UNetBackbone(3,f)
        s.head_pO2=nn.Conv3d(f,1,1); s.head_cap=nn.Conv3d(f,1,1); s.head_met=nn.Conv3d(f,1,1); s.physics=FlashPhysics()
    def forward(s,x,film,dl):
        ft=s.backbone(x,film)
        pO2=torch.sigmoid(s.head_pO2(ft))*(PO2_RANGE[1]-PO2_RANGE[0])+PO2_RANGE[0]
        cap=torch.sigmoid(s.head_cap(ft))*(CAP_RANGE[1]-CAP_RANGE[0])+CAP_RANGE[0]
        met=torch.sigmoid(s.head_met(ft))*(MET_RANGE[1]-MET_RANGE[0])+MET_RANGE[0]
        return s.physics(pO2,cap,met,dl.view(-1,1,1,1,1)),pO2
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

def load_patient(pid,dl,dr,cfg):
    proc=np.load(os.path.join(PROCESSED_DIR,f"{pid}.npz"),allow_pickle=True)
    fmf=np.load(os.path.join(FMF_DIR,f"{pid}_fmf.npz"),allow_pickle=True)
    ct=proc["ct"].astype(np.float32); tissue=proc["tissue_map"].astype(np.int64)
    dn=fmf["dose_normalized"].astype(np.float32); gt=fmf[cfg].astype(np.float32)
    ds=dn*dl; ctn=np.clip((ct+1024.)/4095.,0,1)
    dmax=ds.max(); d01=ds/dmax if dmax>0 else ds; tn=tissue.astype(np.float32)/11.
    inp=np.stack([pad16(ctn),pad16(d01),pad16(tn)],0)[None]
    film=np.array([[dl/15.,dr/500.]],dtype=np.float32)
    return torch.from_numpy(inp),torch.from_numpy(film),pad16(tissue.astype(np.float32)).astype(np.int64),pad16(ds),pad16(gt,1.0)

@torch.no_grad()
def main():
    print(f"\n{'='*64}\n  Experiment A evaluation — heterogeneous ground truth\n{'='*64}\n")
    A=load_ckpt(BlackBoxFLASHNet(32).to(DEVICE),CKPT_A)
    B=load_ckpt(PhysicsFLASHNet(32).to(DEVICE),CKPT_B)
    # sanity
    wA=A.backbone.enc1[0].weight; wB=B.backbone.enc1[0].weight
    print(f"  A loaded (enc1 std {wA.std().item():.4f}), B loaded (enc1 std {wB.std().item():.4f})\n")
    split=np.load(SPLIT_PATH,allow_pickle=True).item(); test=split["test"]
    print(f"  Test patients: {len(test)}\n")
    results={}
    for cfg,dl,dr in EVAL_CONFIGS:
        per_pat=[]
        for pid in test:
            try: inp,film,tis,dose,gt=load_patient(pid,dl,dr,cfg)
            except Exception as e: continue
            inp=inp.to(DEVICE); film=film.to(DEVICE); dlt=film[:,0]*15.
            pa=A(inp,film)[0,0].cpu().numpy()
            pb,_=B(inp,film,dlt); pb=pb[0,0].cpu().numpy()
            valid=(dose>0.5)&(tis!=0)
            if valid.sum()<50: continue
            per_pat.append((pid,float(np.abs(pa-gt)[valid].mean()),float(np.abs(pb-gt)[valid].mean())))
        if not per_pat: continue
        pids=[p for p,_,_ in per_pat]; a=np.array([x for _,x,_ in per_pat]); b=np.array([x for _,_,x in per_pat])
        n=len(pids); W,p=stats.wilcoxon(b,a)
        a_wins=int((a<b).sum())
        results[cfg]={"n":n,"A_mae":float(a.mean()),"A_ci":float(1.96*a.std(ddof=1)/np.sqrt(n)),
                      "B_mae":float(b.mean()),"B_ci":float(1.96*b.std(ddof=1)/np.sqrt(n)),
                      "A_wins":a_wins,"wilcoxon_p":float(p)}
        print(f"  {cfg}: n={n}")
        print(f"    Path A MAE {a.mean():.4f} ± {1.96*a.std(ddof=1)/np.sqrt(n):.4f}")
        print(f"    Path B MAE {b.mean():.4f} ± {1.96*b.std(ddof=1)/np.sqrt(n):.4f}")
        print(f"    A better in {a_wins}/{n} patients, Wilcoxon p={p:.2e}\n")
    with open(os.path.join(SAVE_DIR,"flashnet_expA_eval.json"),"w") as f: json.dump(results,f,indent=2)
    print(f"{'='*64}")
    print("  INTERPRETATION")
    a8=results.get("d8_r400",{})
    if a8:
        if a8["A_mae"]<a8["B_mae"] and a8["wilcoxon_p"]<0.05:
            print("  Path A remains significantly better on heterogeneous ground truth.")
            print("  -> The Path A > Path B ranking is NOT an artifact of per-class physiology.")
            print("  -> Reviewer Comment 1c is answered: conclusion is robust.")
        elif a8["A_mae"]<a8["B_mae"]:
            print("  Path A better but not significant; report as trend.")
        else:
            print("  Path B matches/beats Path A here — ranking is generative-model-dependent.")
            print("  -> Report honestly; the reviewer's concern had merit.")
    print(f"{'='*64}")
    print("  Saved: flashnet_expA_eval.json\n")

if __name__=="__main__": main()
