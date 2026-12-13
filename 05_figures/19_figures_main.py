"""
FLASHNet — Publication Figure Suite v2
=======================================
Reads flashnet_metrics_v2.json + flashnet_figure_volumes_v2.npz

Produces (300 dpi PDF + PNG):
  Fig 1  — Qualitative panel (CT+contours, dose, GT/BB/PH FMF, error)
  Fig 2  — Accuracy: scatter + MAE by FMF range + by tissue
  Fig 3  — Bland-Altman agreement (both models)
  Fig 4  — Dose-level dependence (MAE, gamma, high-sparing, FMF magnitude)
  Fig 5  — Dose-rate dependence
  Fig 6  — FED-DVH clinical sparing per OAR
  Fig 7  — Speed benchmark (log scale)
  Fig 8  — Per-patient consistency

Set INPUT_DIR to where the two dump files live.
"""

import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches

INPUT_DIR = ""  # REQUIRED: input folder (see README for which step produces it)
OUT_DIR = ""  # REQUIRED: output folder for figures
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial"],
    "font.size":9,"axes.linewidth":0.8,"axes.labelsize":9,"axes.titlesize":9.5,
    "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,
    "figure.dpi":150,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":0.06,
})

C_BB="#2166ac"; C_PH="#b2182b"; C_GT="#1a1a1a"; C_CONV="#888888"
FMF_CMAP=LinearSegmentedColormap.from_list("fmf",["#08306b","#2171b5","#6baed6","#c6dbef","#ffffff"],N=256)

def savefig(fig,name):
    for ext in ("pdf","png"): fig.savefig(os.path.join(OUT_DIR,f"{name}.{ext}"))
    plt.close(fig); print(f"  saved {name}")

def load():
    with open(os.path.join(INPUT_DIR,"flashnet_metrics_v2.json")) as f: M=json.load(f)
    V=np.load(os.path.join(INPUT_DIR,"flashnet_figure_volumes_v2.npz"))
    P={}
    for k in V.files:
        pid,fld=k.split("__"); P.setdefault(pid,{})[fld]=V[k]
    return M,P

# tissue class -> contour spec (label, color) for overlay
CONTOURS = {6:("GTV","#e41a1c"), 7:("Brainstem","#4daf4a"), 8:("Optic","#ff7f00")}

# ══════════════════════════════════════════════════════════════
# FIG 1 — Qualitative with contour overlays
# ══════════════════════════════════════════════════════════════
def fig1(P):
    pids=list(P.keys())[:3]
    cols=["CT + structures","Dose (Gy)","Ground-truth FMF","Black-box FMF","Physics FMF","|Error| Black-box","|Error| Physics"]
    fig,axes=plt.subplots(len(pids),7,figsize=(14,2.15*len(pids)))
    if len(pids)==1: axes=axes[None,:]
    for r,pid in enumerate(pids):
        d=P[pid]; ct=d["ct"]; dose=d["dose"]; tis=d["tissue"]
        gt,bb,ph=d["fmf_gt"],d["fmf_bb"],d["fmf_ph"]
        body=ct>-500
        # CT + contours
        ax=axes[r,0]; ax.imshow(ct,cmap="gray",vmin=-150,vmax=200)
        for tc,(lbl,col) in CONTOURS.items():
            mask=(tis==tc)
            if mask.sum()>5:
                ax.contour(mask,levels=[0.5],colors=[col],linewidths=1.0)
        ax.set_ylabel(pid.replace("Burdenko-GBM-","Pt "),fontsize=8)
        # Dose
        ax=axes[r,1]; ax.imshow(ct,cmap="gray",vmin=-150,vmax=200)
        dm=np.ma.masked_where(dose<0.3,dose)
        im=ax.imshow(dm,cmap="turbo",alpha=0.8)
        if r==0: plt.colorbar(im,ax=ax,fraction=0.046,pad=0.02).ax.tick_params(labelsize=6)
        # FMF maps
        for c,arr in enumerate([gt,bb,ph]):
            ax=axes[r,2+c]; am=np.ma.masked_where(~body,arr)
            im=ax.imshow(am,cmap=FMF_CMAP,vmin=0.82,vmax=1.0)
            if r==0 and c==2: plt.colorbar(im,ax=ax,fraction=0.046,pad=0.02).ax.tick_params(labelsize=6)
        # error
        for c,pred in enumerate([bb,ph]):
            ax=axes[r,5+c]; em=np.ma.masked_where(~body,np.abs(pred-gt))
            im=ax.imshow(em,cmap="magma",vmin=0,vmax=0.15)
            if r==0 and c==0: plt.colorbar(im,ax=ax,fraction=0.046,pad=0.02).ax.tick_params(labelsize=6)
        for c in range(7):
            axes[r,c].set_xticks([]); axes[r,c].set_yticks([])
            if r==0: axes[r,c].set_title(cols[c],fontsize=8)
    # legend for contours
    handles=[mpatches.Patch(color=col,label=lbl) for _,(lbl,col) in CONTOURS.items()]
    fig.legend(handles=handles,loc="lower center",ncol=3,fontsize=8,frameon=False,bbox_to_anchor=(0.13,-0.02))
    fig.suptitle("Voxel-wise FLASH modifying factor prediction (8 Gy, 400 Gy/s)",fontsize=10.5,y=1.005)
    fig.tight_layout()
    savefig(fig,"fig1_qualitative")

# ══════════════════════════════════════════════════════════════
# FIG 2 — Accuracy
# ══════════════════════════════════════════════════════════════
def fig2(M):
    cfg="d8_r400"; scat=M["scatter"]
    fig=plt.figure(figsize=(13,4)); gs=GridSpec(1,3,figure=fig,wspace=0.32)
    ax=fig.add_subplot(gs[0,0])
    for mdl,col,lbl in [("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]:
        p=np.array(scat[mdl][cfg]["pred"]); g=np.array(scat[mdl][cfg]["gt"])
        ax.scatter(g,p,s=2,alpha=0.15,color=col,label=lbl,rasterized=True)
    ax.plot([0.6,1],[0.6,1],"k--",lw=0.8,alpha=0.6)
    ax.set_xlabel("Ground-truth FMF"); ax.set_ylabel("Predicted FMF")
    ax.set_xlim(0.6,1.02); ax.set_ylim(0.6,1.02); ax.set_title("(a) Prediction vs ground truth")
    lg=ax.legend(markerscale=4,loc="upper left")
    for lh in lg.legend_handles: lh.set_alpha(1)
    # by range
    ax=fig.add_subplot(gs[0,1])
    ranges=["easy","moderate","high"]; labels=["FMF>0.95","0.85-0.95","FMF<0.85"]
    x=np.arange(3); w=0.36
    for i,(mdl,col) in enumerate([("blackbox",C_BB),("physics",C_PH)]):
        mn=[]; sd=[]
        for r in ranges:
            e=M["summary"][mdl][cfg]["mae_range"].get(r)
            mn.append(e["mean"] if e else 0); sd.append(e["std"] if e else 0)
        ax.bar(x+(i-0.5)*w,mn,w,yerr=sd,capsize=3,color=col,alpha=0.85,label="Black-box" if i==0 else "Physics")
    ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=8); ax.set_ylabel("MAE")
    ax.set_title("(b) Error by FMF range"); ax.legend(); ax.grid(axis="y",alpha=0.3)
    # by tissue
    ax=fig.add_subplot(gs[0,2])
    ts=["gray_matter","white_matter","brainstem","optic_struct","eye","lens"]
    tl=["GM","WM","Brainstem","Optic","Eye","Lens"]; x=np.arange(len(ts))
    for i,(mdl,col) in enumerate([("blackbox",C_BB),("physics",C_PH)]):
        mn=[M["summary"][mdl][cfg]["mae_tissue"].get(t,{}).get("mean",0) for t in ts]
        ax.bar(x+(i-0.5)*w,mn,w,color=col,alpha=0.85,label="Black-box" if i==0 else "Physics")
    ax.set_xticks(x); ax.set_xticklabels(tl,fontsize=7,rotation=30); ax.set_ylabel("MAE")
    ax.set_title("(c) Error by tissue"); ax.legend(); ax.grid(axis="y",alpha=0.3)
    savefig(fig,"fig2_accuracy")

# ══════════════════════════════════════════════════════════════
# FIG 3 — Bland-Altman
# ══════════════════════════════════════════════════════════════
def fig3(M):
    cfg="d8_r400"
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"wspace":0.28})
    for ax,(mdl,col,lbl) in zip(axes,[("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]):
        pp=M["per_patient"][mdl][cfg]
        gt=np.array([r["gt_mean"] for r in pp]); pr=np.array([r["pred_mean"] for r in pp])
        mean=(gt+pr)/2; diff=pr-gt
        md=diff.mean(); sd=diff.std()
        ax.scatter(mean,diff,s=30,color=col,alpha=0.7,edgecolor="k",linewidth=0.4)
        ax.axhline(md,color=col,lw=1.2,label=f"Bias {md:+.4f}")
        ax.axhline(md+1.96*sd,color=col,ls="--",lw=0.9,alpha=0.7,label=f"±1.96 SD")
        ax.axhline(md-1.96*sd,color=col,ls="--",lw=0.9,alpha=0.7)
        ax.axhline(0,color="k",lw=0.6,alpha=0.4)
        ax.set_xlabel("Mean patient FMF (pred, GT)/2"); ax.set_ylabel("Predicted - Ground-truth")
        ax.set_title(f"{lbl} agreement"); ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.suptitle("(Bland-Altman) Per-patient FMF agreement (8 Gy, 400 Gy/s)",fontsize=10,y=1.02)
    savefig(fig,"fig3_bland_altman")

# ══════════════════════════════════════════════════════════════
# FIG 4 — Dose-level dependence
# ══════════════════════════════════════════════════════════════
def fig4(M):
    dls=M["dose_levels"]; cfgs=[f"d{int(d)}_r400" for d in dls]
    avail=[(d,c) for d,c in zip(dls,cfgs) if c in M["summary"]["blackbox"]]
    dls=[d for d,_ in avail]; cfgs=[c for _,c in avail]
    fig,axes=plt.subplots(1,3,figsize=(13,3.8),gridspec_kw={"wspace":0.3})
    for ax,key,ylab,title in [(axes[0],"mae","Overall MAE","(a) Accuracy vs dose"),
                               (axes[1],"gamma","Gamma 2% pass (%)","(b) Gamma vs dose")]:
        for mdl,col,lbl in [("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]:
            mn=[M["summary"][mdl][c][key]["mean"] for c in cfgs]
            sd=[M["summary"][mdl][c][key]["std"] for c in cfgs]
            ax.errorbar(dls,mn,yerr=sd,marker="o",color=col,label=lbl,capsize=3,lw=1.5)
        ax.set_xlabel("Prescription dose (Gy)"); ax.set_ylabel(ylab); ax.set_title(title)
        ax.set_xticks(dls); ax.legend(); ax.grid(alpha=0.3)
    ax=axes[2]
    for mdl,col,lbl in [("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]:
        mn=[]
        for c in cfgs:
            hr=M["summary"][mdl][c]["mae_range"].get("high")
            mn.append(hr["mean"] if hr else np.nan)
        ax.plot(dls,mn,marker="^",color=col,label=lbl,lw=1.5)
    ax.set_xlabel("Prescription dose (Gy)"); ax.set_ylabel("MAE (FMF<0.85)")
    ax.set_title("(c) High-sparing voxel error"); ax.set_xticks(dls); ax.legend(); ax.grid(alpha=0.3)
    savefig(fig,"fig4_dose_level")

# ══════════════════════════════════════════════════════════════
# FIG 5 — Dose-rate dependence
# ══════════════════════════════════════════════════════════════
def fig5(M):
    drs=M["dose_rates"]; cfgs=[f"d8_r{int(r)}" for r in drs]
    avail=[(r,c) for r,c in zip(drs,cfgs) if c in M["summary"]["blackbox"]]
    if len(avail)<2:
        print("  fig5 skipped (need dose-rate sweep data)"); return
    drs=[r for r,_ in avail]; cfgs=[c for _,c in avail]
    fig,axes=plt.subplots(1,2,figsize=(10,3.8),gridspec_kw={"wspace":0.3})
    for mdl,col,lbl in [("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]:
        mn=[M["summary"][mdl][c]["mae"]["mean"] for c in cfgs]
        sd=[M["summary"][mdl][c]["mae"]["std"] for c in cfgs]
        axes[0].errorbar(drs,mn,yerr=sd,marker="o",color=col,label=lbl,capsize=3,lw=1.5)
    axes[0].set_xlabel("Dose rate (Gy/s)"); axes[0].set_ylabel("Overall MAE")
    axes[0].set_title("(a) Accuracy vs dose rate (8 Gy)"); axes[0].set_xscale("log")
    axes[0].set_xticks(drs); axes[0].set_xticklabels([str(int(r)) for r in drs])
    axes[0].legend(); axes[0].grid(alpha=0.3)
    for mdl,col,lbl in [("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]:
        mn=[M["summary"][mdl][c]["gamma"]["mean"] for c in cfgs]
        axes[1].plot(drs,mn,marker="s",color=col,label=lbl,lw=1.5)
    axes[1].set_xlabel("Dose rate (Gy/s)"); axes[1].set_ylabel("Gamma 2% pass (%)")
    axes[1].set_title("(b) Gamma vs dose rate (8 Gy)"); axes[1].set_xscale("log")
    axes[1].set_xticks(drs); axes[1].set_xticklabels([str(int(r)) for r in drs])
    axes[1].legend(); axes[1].grid(alpha=0.3)
    savefig(fig,"fig5_dose_rate")

# ══════════════════════════════════════════════════════════════
# FIG 6 — FED-DVH sparing
# ══════════════════════════════════════════════════════════════
def fig6(M):
    cfg="d8_r400"; fed=M["fed_dvh"]["blackbox"]
    oars=["brainstem","optic_struct","eye","lens"]; labels=["Brainstem","Optic","Eye","Lens"]
    fig,axes=plt.subplots(1,2,figsize=(11,4.2),gridspec_kw={"wspace":0.3})
    x=np.arange(len(oars)); w=0.36
    cm,fm,cs,fs=[],[],[],[]
    for oar in oars:
        recs=fed[cfg][oar]
        if recs:
            c=[r["conv_dmean"] for r in recs]; fl=[r["flash_dmean_gt"] for r in recs]
            cm.append(np.mean(c)); cs.append(np.std(c)); fm.append(np.mean(fl)); fs.append(np.std(fl))
        else: cm.append(0);fm.append(0);cs.append(0);fs.append(0)
    axes[0].bar(x-w/2,cm,w,yerr=cs,capsize=3,color=C_CONV,label="Conventional",alpha=0.9)
    axes[0].bar(x+w/2,fm,w,yerr=fs,capsize=3,color=C_PH,label="FLASH effective",alpha=0.9)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels,fontsize=8)
    axes[0].set_ylabel("Mean dose (Gy)"); axes[0].set_title("(a) OAR mean dose (8 Gy Rx)")
    axes[0].legend(); axes[0].grid(axis="y",alpha=0.3)
    red,rs=[],[]
    for oar in oars:
        recs=fed[cfg][oar]
        if recs:
            r=[x["conv_dmean"]-x["flash_dmean_gt"] for x in recs]; red.append(np.mean(r)); rs.append(np.std(r))
        else: red.append(0);rs.append(0)
    axes[1].barh(x,red,xerr=rs,capsize=3,color=C_PH,alpha=0.85)
    axes[1].set_yticks(x); axes[1].set_yticklabels(labels,fontsize=8)
    axes[1].set_xlabel("Mean dose spared by FLASH (Gy)"); axes[1].set_title("(b) Normal-tissue sparing")
    axes[1].grid(axis="x",alpha=0.3)
    for i,v in enumerate(red): axes[1].text(v+rs[i]+0.02,i,f"{v:.2f} Gy",va="center",fontsize=7)
    savefig(fig,"fig6_fed_dvh")

# ══════════════════════════════════════════════════════════════
# FIG 7 — Speed benchmark
# ══════════════════════════════════════════════════════════════
def fig7(M):
    s=M["speed"]
    fig,ax=plt.subplots(figsize=(6.5,4))
    methods=["PDE solver\n(ground truth)","Physics net","Black-box net"]
    times=[s["pde_est_s"],s["physics_s"],s["blackbox_s"]]
    colors=["#555555",C_PH,C_BB]
    bars=ax.bar(methods,times,color=colors,alpha=0.85,log=True)
    ax.set_ylabel("Time per patient (s, log scale)")
    ax.set_title(f"Computation time: {s['speedup_bb']:.0f}x speedup vs PDE solver")
    for b,t in zip(bars,times):
        label=f"{t*1000:.0f} ms" if t<1 else f"{t:.0f} s"
        ax.text(b.get_x()+b.get_width()/2,t*1.3,label,ha="center",fontsize=8)
    ax.grid(axis="y",alpha=0.3)
    savefig(fig,"fig7_speed")

# ══════════════════════════════════════════════════════════════
# FIG 8 — Per-patient consistency
# ══════════════════════════════════════════════════════════════
def fig8(M):
    cfg="d8_r400"
    fig,ax=plt.subplots(figsize=(9,4))
    bbp=M["per_patient"]["blackbox"][cfg]; php=M["per_patient"]["physics"][cfg]
    pids=[r["pid"].replace("Burdenko-GBM-","") for r in bbp]
    bb_mae=[r["mae"] for r in bbp]; ph_mae=[r["mae"] for r in php]
    order=np.argsort(bb_mae)
    x=np.arange(len(pids)); w=0.4
    ax.bar(x-w/2,[bb_mae[i] for i in order],w,color=C_BB,alpha=0.85,label="Black-box")
    ax.bar(x+w/2,[ph_mae[i] for i in order],w,color=C_PH,alpha=0.85,label="Physics")
    ax.set_xticks(x); ax.set_xticklabels([pids[i] for i in order],rotation=60,fontsize=6)
    ax.set_ylabel("Per-patient MAE"); ax.set_xlabel("Test patient")
    ax.set_title("(Per-patient consistency) FMF MAE across test cohort (8 Gy, 400 Gy/s)")
    ax.legend(); ax.grid(axis="y",alpha=0.3)
    savefig(fig,"fig8_consistency")

def main():
    print("\nFLASHNet Figure Suite v2\n")
    M,P=load()
    print(f"Loaded metrics + {len(P)} volumes\n")
    fig1(P); fig2(M); fig3(M); fig4(M); fig5(M); fig6(M); fig7(M); fig8(M)
    print(f"\nAll figures in {OUT_DIR}")

if __name__=="__main__":
    main()
