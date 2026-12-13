"""
FLASHNet — Publication Figure Generator
========================================
Reads:
  flashnet_metrics.json         (from inference dump)
  flashnet_figure_volumes.npz   (axial slices for qualitative panels)

Produces 5 publication-quality figures (300 dpi PDF + PNG):
  Fig 1 — Qualitative FMF prediction panel (CT, dose, GT, both models, error)
  Fig 2 — Accuracy: scatter density + MAE stratified by FMF range and tissue
  Fig 3 — FED-DVH clinical analysis (conventional vs FLASH dose per OAR)
  Fig 4 — Model comparison across dose levels
  Fig 5 — Method schematic

Run locally or on Kaggle. Set INPUT_DIR to where the two files are.
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
import matplotlib.patches as mpatches

# ══════════════════════════════════════════════════════════════
INPUT_DIR = ""  # REQUIRED: input folder (see README for which step produces it)
OUT_DIR = ""  # REQUIRED: output folder for figures
os.makedirs(OUT_DIR, exist_ok=True)

# Publication style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 9,
    "axes.linewidth": 0.8,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Consistent colors
C_BB = "#2166ac"     # black-box: blue
C_PH = "#b2182b"     # physics: red
C_GT = "#1a1a1a"     # ground truth: near-black

# FMF colormap: white (no sparing, 1.0) → deep blue (high sparing, low FMF)
FMF_CMAP = LinearSegmentedColormap.from_list(
    "fmf", ["#08306b", "#4292c6", "#c6dbef", "#ffffff"], N=256)
DOSE_CMAP = "turbo"
PO2_CMAP = "RdYlBu_r"


def savefig(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT_DIR, f"{name}.{ext}"))
    plt.close(fig)
    print(f"  saved {name}.pdf / .png")


# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════
def load_data():
    with open(os.path.join(INPUT_DIR, "flashnet_metrics.json")) as f:
        metrics = json.load(f)
    vols = np.load(os.path.join(INPUT_DIR, "flashnet_figure_volumes.npz"))
    # Reconstruct per-patient dict
    patients = {}
    for k in vols.files:
        pid, field = k.split("__")
        patients.setdefault(pid, {})[field] = vols[k]
    return metrics, patients


# ══════════════════════════════════════════════════════════════
# FIG 1 — Qualitative panel
# ══════════════════════════════════════════════════════════════
def fig1_qualitative(patients):
    pids = list(patients.keys())[:3]
    ncols = 7
    fig, axes = plt.subplots(len(pids), ncols, figsize=(13, 2.1*len(pids)))
    if len(pids) == 1:
        axes = axes[np.newaxis, :]

    col_titles = ["CT (HU)", "Dose (Gy)", "Ground-truth FMF",
                  "Black-box FMF", "Physics FMF", "|Error| Black-box", "|Error| Physics"]

    for r, pid in enumerate(pids):
        d = patients[pid]
        ct, dose = d["ct"], d["dose"]
        gt, bb, ph = d["fmf_gt"], d["fmf_bb"], d["fmf_ph"]

        # Body mask to blank background
        body = ct > -500

        # CT
        ax = axes[r, 0]
        ax.imshow(ct, cmap="gray", vmin=-200, vmax=200)
        ax.set_ylabel(pid.replace("Burdenko-GBM-", "Patient "), fontsize=8)

        # Dose
        ax = axes[r, 1]
        ax.imshow(ct, cmap="gray", vmin=-200, vmax=200)
        dm = np.ma.masked_where(dose < 0.5, dose)
        im_d = ax.imshow(dm, cmap=DOSE_CMAP, alpha=0.75)
        if r == 0:
            cb = plt.colorbar(im_d, ax=ax, fraction=0.046, pad=0.02)
            cb.ax.tick_params(labelsize=6)

        # FMF maps (GT, BB, PH) — shared fixed scale matching data range (0.82-1.0)
        vmin = 0.82
        for c, (arr, _) in enumerate([(gt, "gt"), (bb, "bb"), (ph, "ph")]):
            ax = axes[r, 2+c]
            am = np.ma.masked_where(~body, arr)
            im_f = ax.imshow(am, cmap=FMF_CMAP, vmin=vmin, vmax=1.0)
            if r == 0 and c == 2:
                cb = plt.colorbar(im_f, ax=ax, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=6)

        # Error maps
        for c, pred in enumerate([bb, ph]):
            ax = axes[r, 5+c]
            err = np.ma.masked_where(~body, np.abs(pred - gt))
            im_e = ax.imshow(err, cmap="hot", vmin=0, vmax=0.15)
            if r == 0 and c == 0:
                cb = plt.colorbar(im_e, ax=ax, fraction=0.046, pad=0.02)
                cb.ax.tick_params(labelsize=6)

        for c in range(ncols):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=8)

    fig.suptitle("Voxel-wise FLASH modifying factor prediction (8 Gy, 400 Gy/s)",
                 fontsize=10, y=1.01)
    fig.tight_layout()
    savefig(fig, "fig1_qualitative")


# ══════════════════════════════════════════════════════════════
# FIG 2 — Accuracy: scatter + stratified error
# ══════════════════════════════════════════════════════════════
def fig2_accuracy(metrics):
    fig = plt.figure(figsize=(13, 4))
    gs = GridSpec(1, 3, figure=fig, wspace=0.32)

    scat = metrics["scatter"]
    cfg = "d8_r400"

    # ── (a) density scatter, both models ──
    ax = fig.add_subplot(gs[0, 0])
    for mdl, col in [("blackbox", C_BB), ("physics", C_PH)]:
        pred = np.array(scat[mdl][cfg]["pred"])
        gt = np.array(scat[mdl][cfg]["gt"])
        ax.scatter(gt, pred, s=2, alpha=0.15, color=col,
                   label=f"{'Black-box' if mdl=='blackbox' else 'Physics'}", rasterized=True)
    ax.plot([0.6, 1.0], [0.6, 1.0], "k--", lw=0.8, alpha=0.6)
    ax.set_xlabel("Ground-truth FMF"); ax.set_ylabel("Predicted FMF")
    ax.set_xlim(0.6, 1.02); ax.set_ylim(0.6, 1.02)
    ax.set_title("(a) Prediction vs ground truth (8 Gy)")
    lg = ax.legend(markerscale=4, loc="upper left")
    for lh in lg.legend_handles:
        lh.set_alpha(1)

    # ── (b) MAE by FMF range ──
    ax = fig.add_subplot(gs[0, 1])
    ranges = ["easy", "moderate", "high"]
    range_labels = ["FMF>0.95\n(low sparing)", "0.85–0.95\n(moderate)", "FMF<0.85\n(high sparing)"]
    x = np.arange(len(ranges))
    w = 0.36
    for i, (mdl, col) in enumerate([("blackbox", C_BB), ("physics", C_PH)]):
        means, stds = [], []
        for r in ranges:
            v = metrics["summary"][mdl][cfg]["mae_by_range"].get(r)
            means.append(v["mean"] if v else 0)
            stds.append(v["std"] if v else 0)
        ax.bar(x + (i-0.5)*w, means, w, yerr=stds, capsize=3,
               color=col, alpha=0.85,
               label="Black-box" if mdl=="blackbox" else "Physics")
    ax.set_xticks(x); ax.set_xticklabels(range_labels, fontsize=7)
    ax.set_ylabel("MAE"); ax.set_title("(b) Error by FMF range (8 Gy)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # ── (c) MAE by tissue ──
    ax = fig.add_subplot(gs[0, 2])
    tissues = ["gray_matter", "white_matter", "brainstem", "optic_struct", "eye", "lens"]
    tlabels = ["GM", "WM", "Brainstem", "Optic", "Eye", "Lens"]
    x = np.arange(len(tissues))
    for i, (mdl, col) in enumerate([("blackbox", C_BB), ("physics", C_PH)]):
        means = []
        for t in tissues:
            v = metrics["summary"][mdl][cfg]["mae_by_tissue"].get(t)
            means.append(v["mean"] if v else 0)
        ax.bar(x + (i-0.5)*w, means, w, color=col, alpha=0.85,
               label="Black-box" if mdl=="blackbox" else "Physics")
    ax.set_xticks(x); ax.set_xticklabels(tlabels, fontsize=7, rotation=30)
    ax.set_ylabel("MAE"); ax.set_title("(c) Error by tissue (8 Gy)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    savefig(fig, "fig2_accuracy")


# ══════════════════════════════════════════════════════════════
# FIG 3 — FED-DVH clinical analysis
# ══════════════════════════════════════════════════════════════
def fig3_fed_dvh(metrics):
    fed = metrics["raw_fed_dvh"]["blackbox"]  # ground-truth FED is model-independent
    cfg = "d8_r400"
    oars = ["brainstem", "optic_struct", "eye", "lens"]
    oar_labels = ["Brainstem", "Optic structures", "Eye", "Lens"]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"wspace": 0.3})

    # ── (a) Conventional vs FLASH Dmean per OAR ──
    ax = axes[0]
    x = np.arange(len(oars))
    w = 0.36
    conv_means, flash_means, conv_std, flash_std = [], [], [], []
    for oar in oars:
        recs = fed[cfg][oar]
        if recs:
            conv = [r["conv_dmean"] for r in recs]
            flash = [r["flash_dmean_gt"] for r in recs]
            conv_means.append(np.mean(conv)); conv_std.append(np.std(conv))
            flash_means.append(np.mean(flash)); flash_std.append(np.std(flash))
        else:
            conv_means.append(0); flash_means.append(0); conv_std.append(0); flash_std.append(0)
    ax.bar(x - w/2, conv_means, w, yerr=conv_std, capsize=3, color="#888888",
           label="Conventional dose", alpha=0.9)
    ax.bar(x + w/2, flash_means, w, yerr=flash_std, capsize=3, color=C_PH,
           label="FLASH effective dose", alpha=0.9)
    ax.set_xticks(x); ax.set_xticklabels(oar_labels, fontsize=8, rotation=15)
    ax.set_ylabel("Mean dose (Gy)")
    ax.set_title("(a) OAR mean dose: conventional vs FLASH (8 Gy Rx)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    # ── (b) Dose reduction (Gy spared) per OAR ──
    ax = axes[1]
    reductions, red_std = [], []
    for oar in oars:
        recs = fed[cfg][oar]
        if recs:
            red = [r["conv_dmean"] - r["flash_dmean_gt"] for r in recs]
            reductions.append(np.mean(red)); red_std.append(np.std(red))
        else:
            reductions.append(0); red_std.append(0)
    bars = ax.barh(x, reductions, xerr=red_std, capsize=3,
                   color=[C_PH if v>0 else "#888" for v in reductions], alpha=0.85)
    ax.set_yticks(x); ax.set_yticklabels(oar_labels, fontsize=8)
    ax.set_xlabel("Mean dose spared by FLASH (Gy)")
    ax.set_title("(b) Normal-tissue sparing per OAR (8 Gy Rx)")
    ax.grid(axis="x", alpha=0.3)
    for i, v in enumerate(reductions):
        ax.text(v + red_std[i] + 0.02, i, f"{v:.2f} Gy", va="center", fontsize=7)

    savefig(fig, "fig3_fed_dvh")


# ══════════════════════════════════════════════════════════════
# FIG 4 — Model comparison across dose levels
# ══════════════════════════════════════════════════════════════
def fig4_comparison(metrics):
    configs = [("d2_r400", 2), ("d8_r400", 8), ("d12_r400", 12)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), gridspec_kw={"wspace": 0.3})

    doses = [c[1] for c in configs]

    # ── (a) Overall MAE vs dose ──
    ax = axes[0]
    for mdl, col, lbl in [("blackbox", C_BB, "Black-box"), ("physics", C_PH, "Physics")]:
        means = [metrics["summary"][mdl][c]["mae_overall"]["mean"] for c, _ in configs]
        stds = [metrics["summary"][mdl][c]["mae_overall"]["std"] for c, _ in configs]
        ax.errorbar(doses, means, yerr=stds, marker="o", color=col, label=lbl, capsize=3, lw=1.5)
    ax.set_xlabel("Prescription dose (Gy)"); ax.set_ylabel("Overall MAE")
    ax.set_title("(a) Accuracy vs dose level")
    ax.set_xticks(doses); ax.legend(); ax.grid(alpha=0.3)

    # ── (b) Gamma pass rate vs dose ──
    ax = axes[1]
    for mdl, col, lbl in [("blackbox", C_BB, "Black-box"), ("physics", C_PH, "Physics")]:
        means = [metrics["summary"][mdl][c]["gamma_2mm"]["mean"] for c, _ in configs]
        ax.plot(doses, means, marker="s", color=col, label=lbl, lw=1.5)
    ax.set_xlabel("Prescription dose (Gy)"); ax.set_ylabel("Gamma 2% pass rate (%)")
    ax.set_title("(b) Gamma pass rate vs dose")
    ax.set_xticks(doses); ax.legend(); ax.grid(alpha=0.3)

    # ── (c) High-sparing MAE vs dose (the hard voxels) ──
    ax = axes[2]
    for mdl, col, lbl in [("blackbox", C_BB, "Black-box"), ("physics", C_PH, "Physics")]:
        means = []
        for c, _ in configs:
            v = metrics["summary"][mdl][c]["mae_by_range"].get("high")
            means.append(v["mean"] if v else np.nan)
        ax.plot(doses, means, marker="^", color=col, label=lbl, lw=1.5)
    ax.set_xlabel("Prescription dose (Gy)"); ax.set_ylabel("MAE (FMF<0.85 voxels)")
    ax.set_title("(c) Error on high-sparing voxels")
    ax.set_xticks(doses); ax.legend(); ax.grid(alpha=0.3)

    savefig(fig, "fig4_comparison")


# ══════════════════════════════════════════════════════════════
# FIG 5 — Method schematic
# ══════════════════════════════════════════════════════════════
def fig5_schematic():
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, text, color, fc=None):
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                                        ec=color, fc=fc or "#ffffff", lw=1.5)
        ax.add_patch(rect)
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.5))

    # Inputs
    box(0.2, 3.6, 1.7, 0.9, "CT\n(HU)", "#444", "#f0f0f0")
    box(0.2, 2.3, 1.7, 0.9, "Dose\n(Gy)", "#444", "#f0f0f0")
    box(0.2, 1.0, 1.7, 0.9, "Tissue\nmap", "#444", "#f0f0f0")

    # Encoder
    box(2.7, 1.8, 2.2, 1.9, "3D U-Net\nencoder\n(FiLM: dose, rate)", C_BB, "#eaf0f7")

    # Two branches
    box(5.6, 3.3, 2.4, 1.2, "Direct FMF head\n(black-box)", C_BB, "#eaf0f7")
    box(5.6, 1.0, 2.4, 1.2, "Physiology heads\npO$_2$, $\\lambda$, m", C_PH, "#f7eaea")

    # Physics layer
    box(8.7, 1.0, 2.2, 1.2, "Differentiable\nO$_2$-depletion\nODE layer", C_PH, "#f7eaea")

    # Output
    box(9.4, 3.2, 1.9, 1.1, "FMF map\nFED = D·FMF", "#1a7a1a", "#eaf7ea")

    # Arrows
    for yi in (4.05, 2.75, 1.45):
        arrow(1.9, yi, 2.7, 2.75)
    arrow(4.9, 3.0, 5.6, 3.7)   # to blackbox head
    arrow(4.9, 2.5, 5.6, 1.6)   # to physio heads
    arrow(8.0, 3.9, 9.4, 3.9)   # blackbox -> output
    arrow(8.0, 1.6, 8.7, 1.6)   # physio -> ODE
    arrow(9.8, 2.2, 10.2, 3.2)  # ODE -> output

    ax.text(6.8, 4.75, "Path A: black-box regression", color=C_BB, fontsize=8, ha="center")
    ax.text(7.5, 0.55, "Path B: physics-constrained", color=C_PH, fontsize=8, ha="center")

    ax.set_title("FLASHNet: two architectures for FMF prediction from CT", fontsize=10)
    savefig(fig, "fig5_schematic")


# ══════════════════════════════════════════════════════════════
def main():
    print(f"\nFLASHNet Figure Generation")
    print(f"Input:  {INPUT_DIR}")
    print(f"Output: {OUT_DIR}\n")

    metrics, patients = load_data()
    print(f"Loaded metrics + {len(patients)} patient volumes\n")

    fig1_qualitative(patients)
    fig2_accuracy(metrics)
    fig3_fed_dvh(metrics)
    fig4_comparison(metrics)
    fig5_schematic()

    print(f"\nAll figures saved to {OUT_DIR}")
    print("  fig1_qualitative  — CT/dose/FMF/error panel")
    print("  fig2_accuracy     — scatter + stratified error")
    print("  fig3_fed_dvh      — clinical OAR sparing")
    print("  fig4_comparison   — accuracy across dose levels")
    print("  fig5_schematic    — method diagram")


if __name__ == "__main__":
    main()
