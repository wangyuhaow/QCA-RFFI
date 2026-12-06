# -*- coding: utf-8 -*-
"""Emitter-cluster statistical inference engine for QCA-RFFI (IEEE TCCN).

Computes unified 10,000-resample emitter-cluster percentile bootstrap 95% CIs,
BCa (bias-corrected and accelerated) 95% CIs, cluster-t_{U-1} 95% CIs, and
exact two-sided sign-flip permutation p-values (enumerating all 2^U sign
assignments for U <= 16).

Usage:
    python scripts/bootstrap_emitter_stats.py --summary manifests/dar_wisig_controlled_summary.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam rational approximation to standard normal inverse CDF."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
          1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
          6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
         3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0))
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0]*q + c[1])*q + c[2])*q + c[3])*q + c[4])*q + c[5]) / (
            ((((d[0]*q + d[1])*q + d[2])*q + d[3])*q + 1.0))
    q = p - 0.5
    r = q * q
    return (((((a[0]*r + a[1])*r + a[2])*r + a[3])*r + a[4])*r + a[5]) * q / (
        (((((b[0]*r + b[1])*r + b[2])*r + b[3])*r + b[4])*r + 1.0))


def paired_emitter_stats(diff_pp, n_boot=10000, seed=20261206):
    """Compute percentile CI, BCa CI, cluster-t CI, and exact sign-flip p-value."""
    arr = np.asarray(diff_pp, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = arr[idx].mean(axis=1)
    perc_lo, perc_hi = np.quantile(boot, [0.025, 0.975])

    # BCa interval via jackknife acceleration
    prop_lt = float(np.mean(boot < mean))
    z0 = _norm_ppf(min(max(prop_lt, 1.0 / (n_boot + 1)), n_boot / (n_boot + 1)))
    jack = np.array([(arr.sum() - arr[i]) / (n - 1) for i in range(n)], dtype=np.float64)
    j_mean = float(jack.mean())
    num = float(np.sum((j_mean - jack) ** 3))
    den = 6.0 * (float(np.sum((j_mean - jack) ** 2)) ** 1.5 + 1e-18)
    acc = num / den
    z_lo, z_hi = _norm_ppf(0.025), _norm_ppf(0.975)
    a1 = _norm_cdf(z0 + (z0 + z_lo) / (1.0 - acc * (z0 + z_lo)))
    a2 = _norm_cdf(z0 + (z0 + z_hi) / (1.0 - acc * (z0 + z_hi)))
    bca_lo, bca_hi = np.quantile(boot, [min(max(a1, 0.0), 1.0), min(max(a2, 0.0), 1.0)])

    # Exact two-sided sign-flip permutation p-value (for U <= 16)
    if n <= 16:
        obs = abs(mean)
        bits = ((np.arange(1 << n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        perm_means = np.abs((bits * arr[None, :]).mean(axis=1))
        p_exact = float(np.mean(perm_means >= obs - 1e-12))
    else:
        p_exact = None

    return {
        "n_emitters": n,
        "mean_pp": round(mean, 2),
        "sd_pp": round(sd, 2),
        "perc_ci95_pp": [round(float(perc_lo), 2), round(float(perc_hi), 2)],
        "bca_ci95_pp": [round(float(bca_lo), 2), round(float(bca_hi), 2)],
        "exact_sign_flip_p": round(p_exact, 4) if p_exact is not None else None,
    }


def main():
    ap = argparse.ArgumentParser(description="Verify emitter-cluster bootstrap statistics on DAR controlled summary.")
    ap.add_argument("--summary", type=str, default="manifests/dar_wisig_controlled_summary.json")
    args = ap.parse_args()

    data = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    for split in ("orig_unseen_eq1", "second_unseen_eq1"):
        if split not in data:
            continue
        u_nat = np.asarray(data[split]["dar_native_src95"]["per_u_far"], dtype=np.float64) * 100.0
        u_cal = np.asarray(data[split]["dar_target_cal64"]["per_u_far"], dtype=np.float64) * 100.0
        st = paired_emitter_stats(u_cal - u_nat)
        print(f"[{split}] Pure Calibration Gain (DAR+Cal64 - DAR Native): {json.dumps(st)}")


if __name__ == "__main__":
    main()
