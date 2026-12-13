"""
FLASHNet — Figure 12: robustness to voxel-heterogeneous ground truth
=====================================================================
Grouped bars of the cohort-mean per-patient MAE (with 95% CI) of Path A and
Path B at 2, 5, 8 and 12 Gy (400 Gy/s), for the standard per-class reference
maps and for the voxel-heterogeneous reference maps.

Reads:
  METRICS_JSON  flashnet_metrics_v2.json  (11_inference_and_metrics.py, per-class GT)
  HET_JSON      flashnet_expA_eval.json   (13_evaluate_robustness_variant.py on the HET maps)
Writes fig12_robustness.png and .pdf (300 dpi) to OUT_DIR.

Requirements: pip install numpy matplotlib
"""

import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS_JSON = ""  # REQUIRED: flashnet_metrics_v2.json from 11_inference_and_metrics.py
HET_JSON = ""      # REQUIRED: flashnet_expA_eval.json from 13_evaluate_robustness_variant.py
OUT_DIR = "."      # output folder

CONFIGS = [("d2_r400", "2 Gy"), ("d5_r400", "5 Gy"), ("d8_r400", "8 Gy"), ("d12_r400", "12 Gy")]
COLORS = {"A_std": "#1f4e9c", "B_std": "#c0392b", "A_het": "#7fa7e0", "B_het": "#ec9a8f"}


def mean_ci(x):
    x = np.asarray(x, float)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def main():
    with open(METRICS_JSON) as f:
        M = json.load(f)["per_patient"]
    with open(HET_JSON) as f:
        H = json.load(f)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    x = np.arange(len(CONFIGS)); w = 0.2
    series = [("A_std", "Path A, per-class GT"), ("B_std", "Path B, per-class GT"),
              ("A_het", "Path A, heterogeneous GT"), ("B_het", "Path B, heterogeneous GT")]
    for i, (key, label) in enumerate(series):
        means, cis = [], []
        for cfg, _ in CONFIGS:
            if key.endswith("std"):
                model = "blackbox" if key.startswith("A") else "physics"
                m, c = mean_ci([r["mae"] for r in M[model][cfg]])
            else:
                r = H.get(cfg, {})
                m, c = (r.get("A_mae", np.nan), r.get("A_ci", np.nan)) if key.startswith("A") \
                    else (r.get("B_mae", np.nan), r.get("B_ci", np.nan))
            means.append(m); cis.append(c)
        ax.bar(x + (i - 1.5) * w, means, w, yerr=cis, capsize=2, color=COLORS[key], label=label,
               error_kw={"lw": 0.8})
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in CONFIGS])
    ax.set_ylabel("Per-patient FMF MAE")
    ax.set_xlabel("Nominal dose (400 Gy/s)")
    ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="upper left")
    os.makedirs(OUT_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT_DIR, f"fig12_robustness.{ext}"))
    plt.close(fig)
    print("Saved fig12_robustness.png / .pdf")


if __name__ == "__main__":
    main()
