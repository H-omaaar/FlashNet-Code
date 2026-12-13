"""
FLASHNet — Supplementary Publication Figures
=============================================
Four additional high-value analyses for a thorough methods paper:

  Fig 9  — Residual spatial distribution (histogram + signed-error map)
  Fig 10 — Calibration / reliability (predicted vs observed FMF, binned)
           makes the physics over-prediction bias explicit
  Fig 11 — Ablation summary (all architecture variants in one panel)
  Fig 12 — PDE ground-truth validation (FMF vs published tissue ranges)

Reads:
  flashnet_metrics_v2.json
  flashnet_figure_volumes_v2.npz
  (Fig 11 uses ABLATION_RESULTS below — fill from your ablation runs)

Set INPUT_DIR. Figs 9,10,12 are data-driven; Fig 11 uses the constants below.
"""

import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

INPUT_DIR = ""  # REQUIRED: input folder (see README for which step produces it)
OUT_DIR = ""  # REQUIRED: output folder for figures
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family":"sans-serif","font.sans-serif":["DejaVu Sans","Arial"],
    "font.size":9,"axes.linewidth":0.8,"axes.labelsize":9,"axes.titlesize":9.5,
    "xtick.labelsize":8,"ytick.labelsize":8,"legend.fontsize":8,
    "figure.dpi":150,"savefig.dpi":300,"savefig.bbox":"tight","savefig.pad_inches":0.06,
})
C_BB="#2166ac"; C_PH="#b2182b"; C_GT="#1a1a1a"

# ── Ablation results (fill from your runs; these are the numbers you reported) ──
# Best validation FMF-MSE and MAE from each ablation run.
ABLATION_RESULTS = {
    "Full (physics)":       {"mae": 0.0061, "val_mse": 0.00056},
    "No physics (black-box)":{"mae": 0.00120, "val_mse": 0.00001},
    "No FiLM":              {"mae": 0.00779, "val_mse": 0.00026},
    "Physics-as-loss":      {"mae": 0.00110, "val_mse": 0.00001},
}

# ── Published tissue pO2 ranges (mmHg) for ground-truth validation ──
LITERATURE_PO2 = {
    "Gray matter":   (30, 40),
    "White matter":  (20, 30),
    "Brainstem":     (25, 35),
    "Optic struct.": (25, 35),
    "Tumor":         (3, 15),
    "CSF":           (35, 45),
    "Lens":          (2, 8),
}
# The values the PDE ground truth actually used (from Phase 1B config)
GT_PO2_USED = {
    "Gray matter": 35, "White matter": 25, "Brainstem": 30,
    "Optic struct.": 30, "Tumor": 8, "CSF": 40, "Lens": 5,
}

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


# ══════════════════════════════════════════════════════════════
# FIG 9 — Residual spatial distribution
# ══════════════════════════════════════════════════════════════
def fig9(M,P):
    cfg="d8_r400"
    fig=plt.figure(figsize=(13,4.2)); gs=GridSpec(1,3,figure=fig,wspace=0.3,width_ratios=[1,1,1.1])

    # (a) signed residual histogram, both models
    ax=fig.add_subplot(gs[0,0])
    scat=M["scatter"]
    for mdl,col,lbl in [("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]:
        p=np.array(scat[mdl][cfg]["pred"]); g=np.array(scat[mdl][cfg]["gt"])
        res=p-g
        ax.hist(res,bins=60,range=(-0.25,0.25),color=col,alpha=0.55,
                label=f"{lbl} (μ={res.mean():+.3f})",density=True)
    ax.axvline(0,color="k",lw=0.8,alpha=0.5)
    ax.set_xlabel("Signed residual (pred − GT)"); ax.set_ylabel("Density")
    ax.set_title("(a) Residual distribution"); ax.legend(fontsize=7)

    # (b) signed error map for one patient, black-box
    pid=list(P.keys())[0]; d=P[pid]; body=d["ct"]>-500
    ax=fig.add_subplot(gs[0,1])
    serr=np.ma.masked_where(~body, d["fmf_bb"]-d["fmf_gt"])
    im=ax.imshow(serr,cmap="RdBu_r",vmin=-0.1,vmax=0.1)
    ax.set_title(f"(b) Signed error — Black-box"); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im,ax=ax,fraction=0.046,pad=0.02).ax.tick_params(labelsize=6)

    # (c) signed error map, physics
    ax=fig.add_subplot(gs[0,2])
    serr=np.ma.masked_where(~body, d["fmf_ph"]-d["fmf_gt"])
    im=ax.imshow(serr,cmap="RdBu_r",vmin=-0.1,vmax=0.1)
    ax.set_title(f"(c) Signed error — Physics"); ax.set_xticks([]); ax.set_yticks([])
    plt.colorbar(im,ax=ax,fraction=0.046,pad=0.02).ax.tick_params(labelsize=6)

    fig.suptitle("Residual analysis (8 Gy, 400 Gy/s). Blue = under-predicts sparing, red = over-predicts",
                 fontsize=9.5,y=1.02)
    savefig(fig,"fig9_residuals")


# ══════════════════════════════════════════════════════════════
# FIG 10 — Calibration / reliability
# ══════════════════════════════════════════════════════════════
def fig10(M):
    cfg="d8_r400"; scat=M["scatter"]
    fig,ax=plt.subplots(figsize=(6,5.2))
    bins=np.linspace(0.80,1.0,11)
    centers=(bins[:-1]+bins[1:])/2
    for mdl,col,lbl in [("blackbox",C_BB,"Black-box"),("physics",C_PH,"Physics")]:
        p=np.array(scat[mdl][cfg]["pred"]); g=np.array(scat[mdl][cfg]["gt"])
        obs_mean=[]; obs_std=[]
        for i in range(len(bins)-1):
            m=(g>=bins[i])&(g<bins[i+1])
            if m.sum()>5:
                obs_mean.append(p[m].mean()); obs_std.append(p[m].std())
            else:
                obs_mean.append(np.nan); obs_std.append(0)
        ax.errorbar(centers,obs_mean,yerr=obs_std,marker="o",color=col,
                    label=lbl,capsize=2,lw=1.4,ms=5)
    ax.plot([0.80,1.0],[0.80,1.0],"k--",lw=1,alpha=0.6,label="Perfect calibration")
    ax.set_xlabel("Ground-truth FMF (binned)"); ax.set_ylabel("Mean predicted FMF")
    ax.set_xlim(0.80,1.005); ax.set_ylim(0.80,1.02)
    ax.set_title("Reliability: predicted vs observed FMF\n(points above diagonal = under-predict sparing)")
    ax.legend(loc="upper left"); ax.grid(alpha=0.3)
    ax.set_aspect("equal")
    savefig(fig,"fig10_calibration")


# ══════════════════════════════════════════════════════════════
# FIG 11 — Ablation summary
# ══════════════════════════════════════════════════════════════
def fig11():
    names=list(ABLATION_RESULTS.keys())
    maes=[ABLATION_RESULTS[n]["mae"] for n in names]
    # sort by MAE ascending
    order=np.argsort(maes)
    names=[names[i] for i in order]; maes=[maes[i] for i in order]
    colors=[C_BB if "black-box" in n.lower() or "loss" in n.lower()
            else (C_PH if "physics" in n.lower() and "full" in n.lower()
                  else "#888888") for n in names]
    fig,ax=plt.subplots(figsize=(8,4))
    bars=ax.barh(range(len(names)),maes,color=colors,alpha=0.85)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names,fontsize=8)
    ax.set_xlabel("Validation MAE (FMF)")
    ax.set_title("Architecture ablation: validation MAE by variant")
    ax.grid(axis="x",alpha=0.3)
    for i,v in enumerate(maes):
        ax.text(v+max(maes)*0.01,i,f"{v:.4f}",va="center",fontsize=8)
    ax.invert_yaxis()
    savefig(fig,"fig11_ablation")


# ══════════════════════════════════════════════════════════════
# FIG 12 — PDE ground-truth validation
# ══════════════════════════════════════════════════════════════
def fig12():
    tissues=list(LITERATURE_PO2.keys())
    y=np.arange(len(tissues))
    fig,ax=plt.subplots(figsize=(7.5,4.5))
    for i,t in enumerate(tissues):
        lo,hi=LITERATURE_PO2[t]
        ax.plot([lo,hi],[i,i],color="#4daf4a",lw=6,alpha=0.5,solid_capstyle="round",
                label="Published range" if i==0 else None)
        used=GT_PO2_USED[t]
        ax.plot(used,i,"o",color=C_PH,ms=9,zorder=3,
                label="PDE ground-truth value" if i==0 else None)
    ax.set_yticks(y); ax.set_yticklabels(tissues,fontsize=9)
    ax.set_xlabel("Baseline tissue pO$_2$ (mmHg)")
    ax.set_title("Ground-truth model parameters vs published physiology")
    ax.legend(loc="lower right"); ax.grid(axis="x",alpha=0.3)
    ax.invert_yaxis()
    savefig(fig,"fig12_gt_validation")


def main():
    print("\nFLASHNet Supplementary Figures\n")
    M,P=load()
    print(f"Loaded metrics + {len(P)} volumes\n")
    fig9(M,P); fig10(M); fig11(); fig12()
    print(f"\nSupplementary figures in {OUT_DIR}")

if __name__=="__main__":
    main()
