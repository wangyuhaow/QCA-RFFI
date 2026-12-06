# QCA-RFFI: Query-Conditioned Enrollment Alignment for Cross-Receiver Open-Set RF Identification

Reference implementation, controlled baseline verification scripts, and reproducibility artifacts for our IEEE TCCN submission:
> **Query-Conditioned Enrollment Alignment for Cross-Receiver Open-Set RF Identification**  
> Yuhao Wang, Junbo Su, Jinhui Cao, Hui Qi, and Xiaoqiang Di (Corresponding Author)

## Method-to-Artifact Name Mapping

| Paper Name | Code Artifact | Description |
|---|---|---|
| **QCA-P** | `proto_50` | Path-A bounded alignment ($\eta=0.5$) + Path-B decoupled query-conditioned prototype verifier |
| **QCA-K** | `pkt_00` | Path-A bounded alignment + Path-B decoupled uniform packetwise verifier (ablation) |
| **QCA-G** | `conditioned_gaussian` | Zero-shot Path-A weights plugged into shrinkage Gaussian Mahalanobis verifier |
| **Static-Gauss** | `standalone_mlgpn` | Static shrinkage Gaussian Mahalanobis baseline |
| **Perm-Ctrl** | `permuted_proto50` | Equal-marginal same-context cyclic permutation control ($\Delta^{\mathrm{perm}}$) |
| **Static-Pair** | `explicit_pair` | Equal-weight static alignment control (Layer-1 ablation) |
| **DAR (+Target Cal.)** | `qca_rffi/dar_model.py` | Zero-target cross-receiver DG baseline (Zhou *et al.*, IEEE TCCN 2026) and calibrated variant |

## Repository Structure (Public vs. Private Policy)

Following standard IEEE physical-layer security reproducibility practice during peer review:
- **Publicly Released Here:**
  - `qca_rffi/descriptor.py` — Exact 48-D same-packet conditional response descriptor $D(x)=[M;\Delta]$ and equal-marginal cyclic permutation control $\Delta^{\mathrm{perm}}$.
  - `qca_rffi/calibration.py` — Algorithm 1 (legitimate-only claim-centered calibration $\lambda=0.75$, zero-extra-calibration `Split-32`, and OSCR/CIAR/FAR/WID metrics).
  - `qca_rffi/dar_model.py` — Faithful PyTorch implementation of DAR (18-layer 1D ResNet + class-specific $1\times 1$ convolutional autoencoders + $\mathcal{L}_{\mathrm{mi}}, \mathcal{L}_{\mathrm{EWSC}}, \mathcal{L}_{\mathrm{CWSC}}$) used in Table VIII and Supplementary Sec. S-XXIII.
  - `scripts/verify_prop1_invariance.py` — Standalone numerical verification of Property 1 (post-DC complex gain, phase, and linear phase-ramp rescaling invariance to $10^{-8}\text{--}10^{-7}$).
  - `scripts/split_generator_and_validator.py` — Lightweight seed-based disjoint split generator (`Fit / Known / Unknown` + `Seen / Unseen Rx`) and anti-leakage JSON/SHA-256 manifest validator.
  - `scripts/verify_dar_native.py` — Native 6-emitter WiSig `SingleDay.pkl` sanity check for our DAR reproduction ($63.89\%$ mean OSCR vs. published $63.95\%$).
  - `scripts/bootstrap_emitter_stats.py` — Unified 10,000-resample emitter-cluster percentile & BCa bootstrap 95% CI and exact two-sided sign-flip permutation test engine.
  - `manifests/` — Internally pre-specified SHA-256 manifest hash (`24e1a1e3...a5c4bca3`), public WiSig receiver/device split manifest, and sanitized aggregate summary JSONs (`dar_native_sanity.json`, `dar_wisig_controlled_summary.json`).
- **Kept Private During Review (Available Upon Acceptance / Reasonable Request):**
  - Proprietary pretrained checkpoints (`*.pt`), full end-to-end neural backbone weights, and raw self-acquired BearPi SLE I/Q captures.

## Quick Verification

```bash
pip install numpy
python scripts/verify_prop1_invariance.py
python scripts/bootstrap_emitter_stats.py --summary manifests/dar_wisig_controlled_summary.json
```

## Public Datasets Used
- **WiSig ManyTx & SingleDay (802.11a/g OFDM):** Hanna *et al.*, IEEE Access, 2022.
- **ROBUST-6G (866 MHz 2-GFSK):** Ayyıldız *et al.*, EuCNC/6G Summit, 2026.
- **OSU LoRa (915 MHz CSS):** Elmaghbub & Hamdaoui, IEEE Access, 2021.
- **BearPi SLE (2.424 GHz GFSK):** Self-acquired (anonymized sync-field artifacts to be released upon acceptance).
