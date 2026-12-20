# QCA-RFFI: Query-Conditioned Enrollment Alignment for Cross-Receiver Open-Set RF Fingerprint Identification

Reference implementation, public dataset release/links, split manifests, and reproducibility verification scripts for our IEEE TCCN submission:
> **Query-Conditioned Enrollment Alignment for Cross-Receiver Open-Set RF Fingerprint Identification**  
> Yuhao Wang, Junbo Su, Jinhui Cao, Hui Qi, and Xiaoqiang Di (Corresponding Author)

---

## Data Availability & Datasets

All experimental data used in this study are publicly accessible—either hosted directly here (for our self-acquired **BearPi SLE** dataset) or linked to their official persistent repositories (for the three public third-party benchmarks) without redundant re-upload. See **[`DATASETS.md`](DATASETS.md)** for full schemas, checksums, and preprocessing specifications.

| Dataset | Role / Band | Access & Download | Exact Split Manifest |
|---|---|---|---|
| **BearPi SLE** *(self-acquired)* | 2.424 GHz GFSK, 14 boards, 2× USRP N210, 3 dates (`22,624` sync-field bursts, `L = 168`) | **[Download via GitHub Release `v1.0-data` (14.09 MB, CC BY 4.0)](https://github.com/wangyuhaow/QCA-RFFI/releases/tag/v1.0-data)** | [`manifests/sle_syncfield_verification.json`](manifests/sle_syncfield_verification.json), [`manifests/sle_groups.csv`](manifests/sle_groups.csv) |
| **WiSig ManyTx & SingleDay** | 2.462 GHz 802.11a/g OFDM, 25 MS/s (Hanna *et al.*, IEEE Access 2022) | [UCLA CORES Portal](https://cores.ee.ucla.edu/downloads/datasets/wisig/) · [`wisig-examples`](https://github.com/WiSig-dataset/wisig-examples) · [DOI](https://doi.org/10.1109/ACCESS.2022.3154790) | [`manifests/wisig_split_manifest.json`](manifests/wisig_split_manifest.json), [`manifests/wisig_independent_manifest.json`](manifests/wisig_independent_manifest.json) |
| **ROBUST-6G** *(RF Fingerprinting Migration)* | 866 MHz 2-GFSK, 30 CC13XX Tx, 3 SDRs (Ayyıldız *et al.*, EuCNC/6G Summit 2026) | [Zenodo Record 14801935](https://zenodo.org/records/14801935) · [DOI `10.5281/zenodo.14801935`](https://doi.org/10.5281/zenodo.14801935) | [`manifests/robust6g_split_manifest.json`](manifests/robust6g_split_manifest.json) |
| **OSU LoRa** *(Diff-Receivers Setup)* | 915 MHz CSS, 25 Pycom Tx, 2× USRP B210 (Elmaghbub & Hamdaoui, IEEE Access 2021) | [OSU NetSTAR Portal](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/) · [Diff-Rx Indoor Folder](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Receivers_Setup/Diff_Receivers_Setup_Indoor_DiffTx/) · [DOI](https://doi.org/10.1109/ACCESS.2021.3121606) | [`manifests/lora_split_manifest.json`](manifests/lora_split_manifest.json) |

> **Scope Note:** The released BearPi SLE archive (`BearPi_SLE_SyncField_Dataset_v1.zip`, SHA-256 `2be34bb74c414e176ab0c5e996232595baf727b75d8b36c85de62b411b398ba7`) provides 100% of the anonymized 42-symbol public synchronization-field waveforms (`L = 168`, `complex64`) and pre-registered split manifests consumed by all SLE experiments in the manuscript. Full raw burst captures beyond the public sync field and trained model checkpoints (`*.pt`) remain restricted as noted in Section VI-B of the manuscript.

---

## Method-to-Artifact Name Mapping

| Paper Name | Code Artifact | Description |
|---|---|---|
| **QCA-P** | `proto_50` | Path-A bounded alignment ($\eta=0.5$) + Path-B decoupled query-conditioned prototype verifier |
| **QCA-K** | `pkt_00` | Path-A bounded alignment + Path-B decoupled uniform packetwise verifier (ablation) |
| **QCA-G** | `conditioned_gaussian` | Zero-shot Path-A weights plugged into shrinkage Gaussian Mahalanobis verifier |
| **Static-Gauss** | `standalone_mlgpn` | Static shrinkage Gaussian Mahalanobis baseline |
| **Perm-Ctrl** | `permuted_proto50` | Equal-marginal same-context cyclic permutation control ($\Delta^{\mathrm{perm}}$) |
| **Static-Pair** | `explicit_pair` | Equal-weight static alignment control (Layer-1 ablation) |
| **DAR (+Target Cal.)** | `qca_rffi/dar_model.py` | Local diagnostic reproduction of DAR (Zhou *et al.*, IEEE TCCN 2026; Table V & Section V-D) |

---

## Repository Structure

- **Core Algorithms (`qca_rffi/`):**
  - `qca_rffi/descriptor.py` — Exact 48-D same-packet conditional response descriptor $D(x)=[M;\Delta]$ and equal-marginal cyclic permutation control $\Delta^{\mathrm{perm}}$.
  - `qca_rffi/calibration.py` — Algorithm 1 (legitimate-only claim-centered calibration $\lambda=0.75$, zero-extra-calibration `Split-32`, and OSCR/CIAR/FAR/WID metrics).
  - `qca_rffi/dar_model.py` — Local PyTorch implementation of DAR (18-layer 1D ResNet + class-specific $1\times 1$ convolutional autoencoders + mutual-information and spectral-coherence losses) used in the Table V local diagnostic.
- **Verification & Analysis Scripts (`scripts/`):**
  - `scripts/verify_sle_dataset.py` — Verifies `BearPi_SLE_SyncField_Dataset_v1.zip` (SHA-256 manifests, all 276 `.npz` files / 22,624 bursts, zero dev/test digest overlap, and Property 1 invariance on real SLE `n210-2` test bursts).
  - `scripts/verify_prop1_invariance.py` — Standalone numerical verification of Property 1 (post-DC complex gain, phase, and linear phase-ramp rescaling invariance).
  - `scripts/split_generator_and_validator.py` — Seed-based disjoint split generator (`Fit / Known / Unknown` + `Seen / Unseen Rx`) and anti-leakage JSON/SHA-256 manifest validator.
  - `scripts/verify_dar_native.py` — Local single-day 6-emitter WiSig `SingleDay.pkl` diagnostic script for DAR.
  - `scripts/bootstrap_emitter_stats.py` — 10,000-resample emitter-cluster percentile & BCa bootstrap 95% CI and exact two-sided sign-flip permutation test engine.
- **Data Documentation & Split Manifests (`DATASETS.md`, `manifests/`):**
  - `DATASETS.md` — Official dataset links, DOIs, checksums, and BearPi SLE dataset card.
  - `manifests/wisig_split_manifest.json` & `manifests/wisig_independent_manifest.json` — Sanitized WiSig Roster 1 and independent Roster 2 split manifests.
  - `manifests/robust6g_split_manifest.json` & `manifests/lora_split_manifest.json` — Sanitized ROBUST-6G and OSU LoRa split manifests.
  - `manifests/sle_syncfield_verification.json` & `manifests/sle_groups.csv` — BearPi SLE pre-registered SHA-256 verification summary and 84-unit split table.
  - `manifests/one_shot_manifest.sha256`, `manifests/dar_native_sanity.json`, `manifests/dar_wisig_controlled_summary.json` — Pre-registered hash and sanitized summary artifacts.

---

## Quick Verification

```bash
pip install numpy

# 1. Verify Property 1 invariance on synthetic waveforms
python scripts/verify_prop1_invariance.py

# 2. Verify emitter-cluster bootstrap & exact sign-flip statistics
python scripts/bootstrap_emitter_stats.py --summary manifests/dar_wisig_controlled_summary.json

# 3. Download BearPi_SLE_SyncField_Dataset_v1.zip from Releases (v1.0-data) and verify all 22,624 bursts
python scripts/verify_sle_dataset.py --zip BearPi_SLE_SyncField_Dataset_v1.zip
```
