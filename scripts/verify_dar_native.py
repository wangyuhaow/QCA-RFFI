# -*- coding: utf-8 -*-
"""Sanity check of DAR (Zhou et al., IEEE TCCN 2026) on its native 6-emitter WiSig SingleDay benchmark.

Usage:
    python scripts/verify_dar_native.py --single-day-pkl /path/to/SingleDay.pkl --out-json manifests/dar_native_sanity.json
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qca_rffi.dar_model import train_dar, score_dar


def compute_oscr(scores, y, n_known):
    """Standard OSCR (area under CCR vs FPR curve)."""
    pred = scores.argmax(axis=1)
    conf = scores.max(axis=1)
    is_k = y < n_known
    is_u = ~is_k
    k_conf = conf[is_k]
    k_corr = (pred[is_k] == y[is_k]).astype(np.float64)
    u_conf = conf[is_u]

    acc = float(k_corr.mean())
    auroc = float(roc_auc_score(
        np.concatenate([np.ones(len(k_conf)), np.zeros(len(u_conf))]),
        np.concatenate([k_conf, u_conf]),
    ))
    u_sorted = np.sort(u_conf)[::-1]
    fprs = np.concatenate([[0.0], np.arange(1, len(u_sorted) + 1) / len(u_sorted), [1.0]])
    ccrs = [0.0]
    k_corr_conf = np.sort(k_conf[k_corr > 0.5])
    n_k = len(k_conf)
    for t in u_sorted:
        idx = np.searchsorted(k_corr_conf, t, side="left")
        ccrs.append((len(k_corr_conf) - idx) / n_k)
    ccrs.append(acc)
    ccrs = np.asarray(ccrs, dtype=np.float64)
    oscr = float(np.trapz(ccrs, fprs))
    return {"acc": acc * 100.0, "auroc": auroc * 100.0, "oscr": oscr * 100.0}


def main():
    ap = argparse.ArgumentParser(description="Verify DAR reproduction on WiSig SingleDay.pkl (6 emitters).")
    ap.add_argument("--single-day-pkl", type=str, required=True, help="Path to WiSig SingleDay.pkl")
    ap.add_argument("--out-json", type=str, default="dar_native_sanity.json", help="Output JSON path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.single_day_pkl, "rb") as f:
        sd = pickle.load(f)
    tx_list = list(sd["tx_list"])
    rx_list = list(sd["rx_list"])
    data = sd["data"]

    emitters = ["14-10", "14-7", "20-15", "20-19", "6-15", "8-20"]
    known_tx = [tx_list.index(t) for t in emitters[:5]]
    unk_tx = [tx_list.index(emitters[5])]

    src_rxs = ["14-7", "2-1", "13-13"]
    tgt_rxs = ["1-1", "20-1", "7-14", "7-7", "8-8"]

    out = {}
    for eq_idx, eq_name in ((1, "equalized"),):
        xs, ys, ds = [], [], []
        for di, rname in enumerate(src_rxs):
            ri = rx_list.index(rname)
            for ci, ti in enumerate(known_tx):
                arr = np.asarray(data[ti][ri][0][eq_idx], dtype=np.float32)[:1000]
                arr = np.transpose(arr, (0, 2, 1))
                xs.append(arr)
                ys.append(np.full(len(arr), ci, dtype=np.int64))
                ds.append(np.full(len(arr), di, dtype=np.int64))
        x_tr = np.concatenate(xs, axis=0)
        y_tr = np.concatenate(ys, axis=0)
        d_tr = np.concatenate(ds, axis=0)
        print(f"=== Native DAR check ({eq_name}): train={x_tr.shape} ===", flush=True)
        mdl = train_dar(x_tr, y_tr, d_tr, num_classes=5, num_domains=3, device=device,
                        seed=args.seed, epochs_s1=50, epochs_s2=50, batch_size=64, recon_scale=4.0, verbose=True)

        res_eq = {}
        oscrs, accs = [], []
        for rname in tgt_rxs:
            ri = rx_list.index(rname)
            xt, yt = [], []
            for ci, ti in enumerate(known_tx):
                arr = np.transpose(np.asarray(data[ti][ri][0][eq_idx], dtype=np.float32)[:1000], (0, 2, 1))
                xt.append(arr)
                yt.append(np.full(len(arr), ci, dtype=np.int64))
            for ti in unk_tx:
                arr = np.transpose(np.asarray(data[ti][ri][0][eq_idx], dtype=np.float32)[:1000], (0, 2, 1))
                xt.append(arr)
                yt.append(np.full(len(arr), 5, dtype=np.int64))
            xt = np.concatenate(xt, axis=0)
            yt = np.concatenate(yt, axis=0)
            sc = score_dar(mdl, xt, device)
            m = compute_oscr(sc, yt, n_known=5)
            res_eq[rname] = {k: round(v, 2) for k, v in m.items()}
            oscrs.append(m["oscr"])
            accs.append(m["acc"])
            print(f"  [{eq_name}] target {rname}: ACC={m['acc']:.2f}% AUROC={m['auroc']:.2f}% OSCR={m['oscr']:.2f}%", flush=True)
        res_eq["mean_oscr"] = round(float(np.mean(oscrs)), 2)
        res_eq["mean_acc"] = round(float(np.mean(accs)), 2)
        print(f"  ==> [{eq_name}] MEAN OSCR={res_eq['mean_oscr']:.2f}% MEAN ACC={res_eq['mean_acc']:.2f}%", flush=True)
        out[eq_name] = res_eq

    out["elapsed_sec"] = round(time.time() - t0, 1)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {args.out_json} in {out['elapsed_sec']} s", flush=True)


if __name__ == "__main__":
    main()
