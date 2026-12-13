"""
FLASHNet — Statistical analysis (Table 2, Bland–Altman, patient-level CIs)
==========================================================================
Reads the per-patient results written by 11_inference_and_metrics.py
(flashnet_metrics_v2.json, key "per_patient") and computes, for every
delivery configuration:

  * cohort mean of the per-patient MAE (each patient weighted equally),
  * BCa 95% bootstrap CI of that mean (2000 resamples, patient level),
  * number of patients in which Path A has the lower MAE,
  * two-sided paired Wilcoxon signed-rank test (Path B vs Path A),
  * matched-pairs rank-biserial correlation r_rb = (W+ - W-) / (W+ + W-),
    positive when Path A has the lower error,
  * Holm–Bonferroni step-down adjustment across the four dose levels at
    400 Gy/s, with the monotonicity rule
        p_adj(k) = max(p_adj(k-1), (m - k + 1) * p(k)),  capped at 1,
  * Bland–Altman bias of the per-patient mean FMF (prediction - reference)
    with 95% limits of agreement and 95% CIs of the bias and of the limits.

Output: flashnet_statistics.json and flashnet_table2.csv in SAVE_DIR.

Requirements: pip install numpy scipy pandas
"""

import os
import json
import numpy as np
import pandas as pd
from scipy import stats

METRICS_JSON = ""  # REQUIRED: flashnet_metrics_v2.json written by 11_inference_and_metrics.py
SAVE_DIR = "."     # output folder

MODEL_A = "blackbox"   # key of Path A (unconstrained) in the JSON
MODEL_B = "physics"    # key of Path B (physics-constrained) in the JSON
HOLM_FAMILY = ["d2_r400", "d5_r400", "d8_r400", "d12_r400"]
N_BOOT = 2000
SEED = 0


def bca_ci(x, n_boot=N_BOOT, seed=SEED):
    x = np.asarray(x, float)
    if len(x) < 3 or np.allclose(x, x[0]):
        return float(x.mean()), float(x.mean())
    res = stats.bootstrap((x,), np.mean, n_resamples=n_boot, method="BCa",
                          random_state=np.random.default_rng(seed))
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def rank_biserial(a, b):
    """Positive when a (Path A error) is lower than b (Path B error)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    w_plus, w_minus = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((w_plus - w_minus) / (w_plus + w_minus))


def holm(pvals):
    """Holm–Bonferroni step-down adjusted p values, monotone, capped at 1."""
    keys = list(pvals)
    order = sorted(keys, key=lambda k: pvals[k])
    m, running, out = len(keys), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = running
    return out


def bland_altman(diff):
    diff = np.asarray(diff, float)
    n, bias, sd = len(diff), float(diff.mean()), float(diff.std(ddof=1))
    t = stats.t.ppf(0.975, n - 1)
    se_bias = sd / np.sqrt(n)
    se_loa = sd * np.sqrt(3.0 / n)          # Bland & Altman (1999)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    return {"n": n, "bias": bias, "bias_ci": [bias - t * se_bias, bias + t * se_bias],
            "loa": [lo, hi],
            "loa_low_ci": [lo - t * se_loa, lo + t * se_loa],
            "loa_high_ci": [hi - t * se_loa, hi + t * se_loa]}


def main():
    with open(METRICS_JSON) as f:
        M = json.load(f)
    pp = M["per_patient"]
    results, rows = {}, []
    for cfg in pp[MODEL_A]:
        A = {r["pid"]: r for r in pp[MODEL_A][cfg]}
        B = {r["pid"]: r for r in pp[MODEL_B][cfg]}
        pids = sorted(set(A) & set(B))
        a = np.array([A[p]["mae"] for p in pids])
        b = np.array([B[p]["mae"] for p in pids])
        w = stats.wilcoxon(b, a, alternative="two-sided")
        res = {"n": len(pids),
               "A_mae": float(a.mean()), "A_ci": bca_ci(a),
               "B_mae": float(b.mean()), "B_ci": bca_ci(b),
               "A_lower": int((a < b).sum()),
               "p": float(w.pvalue), "r_rb": rank_biserial(a, b),
               "bland_altman_A": bland_altman([A[p]["pred_mean"] - A[p]["gt_mean"] for p in pids]),
               "bland_altman_B": bland_altman([B[p]["pred_mean"] - B[p]["gt_mean"] for p in pids])}
        results[cfg] = res
    padj = holm({c: results[c]["p"] for c in HOLM_FAMILY if c in results})
    for c, v in padj.items():
        results[c]["p_holm"] = v
    for cfg, r in results.items():
        rows.append({"config": cfg, "n": r["n"],
                     "PathA_MAE": f"{r['A_mae']:.3f} [{r['A_ci'][0]:.3f}-{r['A_ci'][1]:.3f}]",
                     "PathB_MAE": f"{r['B_mae']:.3f} [{r['B_ci'][0]:.3f}-{r['B_ci'][1]:.3f}]",
                     "PathA_lower": f"{r['A_lower']}/{r['n']}",
                     "p_unadjusted": f"{r['p']:.3g}",
                     "p_holm": f"{r['p_holm']:.3g}" if "p_holm" in r else "",
                     "r_rb": f"{r['r_rb']:+.2f}"})
    table = pd.DataFrame(rows)
    os.makedirs(SAVE_DIR, exist_ok=True)
    table.to_csv(os.path.join(SAVE_DIR, "flashnet_table2.csv"), index=False)
    with open(os.path.join(SAVE_DIR, "flashnet_statistics.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(table.to_string(index=False))
    for cfg in ("d8_r400",):
        if cfg in results:
            for k in ("bland_altman_A", "bland_altman_B"):
                ba = results[cfg][k]
                print(f"\n  {cfg} {k}: bias {ba['bias']:+.4f} "
                      f"[{ba['bias_ci'][0]:+.4f}, {ba['bias_ci'][1]:+.4f}], "
                      f"LoA {ba['loa'][0]:+.4f} to {ba['loa'][1]:+.4f}")


if __name__ == "__main__":
    main()
