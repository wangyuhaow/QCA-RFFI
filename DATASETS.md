# Datasets and Data Availability Guide

This document provides complete access instructions, official links, cryptographic checksums, and split manifests for all four wireless datasets evaluated in:

> **Query-Conditioned Enrollment Alignment for Cross-Receiver Open-Set RF Fingerprint Identification**  
> Yuhao Wang, Junbo Su, Jinhui Cao, Hui Qi, and Xiaoqiang Di (Corresponding Author)  
> *IEEE Transactions on Cognitive Communications and Networking (TCCN)*

To comply with open-data policies while avoiding redundant redistribution of large third-party archives, our **self-acquired BearPi SLE dataset is publicly hosted directly in this repository's GitHub Releases**, whereas the three publicly available benchmark datasets (**WiSig**, **ROBUST-6G**, and **OSU LoRa**) are linked directly to their canonical upstream repositories together with our exact sanitized split manifests in [`manifests/`](manifests/).

---

## Summary Table

| Dataset | Protocol / Band / Rate | Source Type | Direct Access / Download Link | Split Manifest in This Repo |
|---|---|---|---|---|
| **BearPi SLE** *(self-acquired)* | 2.424 GHz GFSK, 4 MS/s (SPS 4), 14 boards, 2× USRP N210, 3 dates | **Hosted here** (CC BY 4.0) | [GitHub Release `v1.0-data` (`BearPi_SLE_SyncField_Dataset_v1.zip`, 14.09 MB)](https://github.com/wangyuhaow/QCA-RFFI/releases/tag/v1.0-data) | [`manifests/sle_syncfield_verification.json`](manifests/sle_syncfield_verification.json), [`manifests/sle_groups.csv`](manifests/sle_groups.csv) |
| **WiSig ManyTx & SingleDay** | 2.462 GHz 802.11a/g OFDM, 25 MS/s, up to 150 Tx, USRP grid, 4 days | Public third-party (UCLA CORES) | [UCLA CORES WiSig Portal](https://cores.ee.ucla.edu/downloads/datasets/wisig/) · [Official `wisig-examples`](https://github.com/WiSig-dataset/wisig-examples) · [Paper DOI](https://doi.org/10.1109/ACCESS.2022.3154790) | [`manifests/wisig_split_manifest.json`](manifests/wisig_split_manifest.json), [`manifests/wisig_independent_manifest.json`](manifests/wisig_independent_manifest.json) |
| **ROBUST-6G** *(RF Fingerprinting Migration)* | 866 MHz 2-GFSK, 400 kS/s (SPS 8), 30 TI CC13XX Tx, 3 SDRs (2× XTRX + B200 Mini), 3 distances | Public third-party (Zenodo, CC BY 4.0) | [Zenodo Record 14801935](https://zenodo.org/records/14801935) · [DOI `10.5281/zenodo.14801935`](https://doi.org/10.5281/zenodo.14801935) · [Paper DOI](https://doi.org/10.1109/EuCNC/6GSummit68295.2026.11577304) | [`manifests/robust6g_split_manifest.json`](manifests/robust6g_split_manifest.json) |
| **OSU LoRa** *(Diff-Receivers Setup)* | 915 MHz CSS, 1 MS/s, 125 kHz BW, 25 Pycom Tx, 2× USRP B210 (`Recv1`, `Recv2`) | Public third-party (OSU NetSTAR Lab) | [OSU NetSTAR RFFP Portal](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/) · [Cross-Receiver Indoor Directory](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Receivers_Setup/Diff_Receivers_Setup_Indoor_DiffTx/) · [Paper DOI](https://doi.org/10.1109/ACCESS.2021.3121606) | [`manifests/lora_split_manifest.json`](manifests/lora_split_manifest.json) |

---

## 1. BearPi SLE Cross-Receiver Sync-Field Dataset (Self-Acquired — Hosted Here)

- **Download (GitHub Release `v1.0-data`):**
  - Archive: [`BearPi_SLE_SyncField_Dataset_v1.zip`](https://github.com/wangyuhaow/QCA-RFFI/releases/download/v1.0-data/BearPi_SLE_SyncField_Dataset_v1.zip) (`14,777,768` bytes / `14.09 MB`)
  - Checksum file: [`BearPi_SLE_SyncField_Dataset_v1.zip.sha256`](https://github.com/wangyuhaow/QCA-RFFI/releases/download/v1.0-data/BearPi_SLE_SyncField_Dataset_v1.zip.sha256)
  - SHA-256: `2be34bb74c414e176ab0c5e996232595baf727b75d8b36c85de62b411b398ba7`
  - License: **CC BY 4.0**
- **Hardware & Signal Configuration:**
  - **Transmitters:** 14 same-batch BearPi SparkLink Low Energy (SLE) boards (`01`–`14`), all configured with identical MAC address `EE:DD:CC:BB:AA:06`. Known/enrolled set `K = 8` (`01`–`08`); unknown set `U = 6` (`09`–`14`).
  - **Receivers:** Two Ettus USRP N210 receivers with UBX daughterboards and independent TCXOs (`n210-1`, `n210-2`), recorded without an RF splitter (median SNRs: `30.43 dB` and `30.51 dB`).
  - **Dates:** Three capture sessions (`10.12`, `10.26`, `10.30`, October 2026).
  - **Anti-Shortcut Window:** Strictly the 42-symbol public synchronization field (`L = 168` `complex64` samples at 4 MS/s, SPS = 4). Full raw burst payloads beyond the public sync field remain restricted as stated in the manuscript.
- **Included Splits (`276` `.npz` files, `22,624` sync-aligned bursts total):**
  - `development/`: `registration` (`1,536`), `fit` (`3,808`), `calibration` (`4,608` = `288`/class across 3 dates), `validation` (`4,608`) across boards `01`–`08` (chronologically disjoint fractions `[0,0.10]`, `[0.12,0.29]`, `[0.31,0.39]`, `[0.41,0.51]`).
  - `test/`: `8,064` bursts (`96` per board × `14` boards × `2` receivers × `3` dates, from `[0.53, 0.67]`).
  - Integrity files inside archive: `manifest.json` (SHA-256 `279bc482480791bc22bf68e8aeae0f403c26ef143ab1bf6d74504412e72bf2eb`), `verification.json`, `groups.csv`, `development_unchanged_sha256.json`, `reservation_boundary_audit.json`, `test/materialization_meta.json`, and `sealed/test_reservation_53_67.json` (SHA-256 `b5e65db2aea32c96f1cb4aa983c31a977f08f8522018497901d1374fe85614d1`).
- **One-Command Local Verification:**
  ```bash
  python scripts/verify_sle_dataset.py --zip BearPi_SLE_SyncField_Dataset_v1.zip
  ```

---

## 2. WiSig ManyTx & SingleDay (Public — Official External Links)

- **Official Dataset Page (UCLA CORES Lab):** <https://cores.ee.ucla.edu/downloads/datasets/wisig/>
- **Official Loader & Utilities Repository:** <https://github.com/WiSig-dataset/wisig-examples>
- **Compact Subsets Used in Our Experiments** (direct links listed on the UCLA CORES WiSig page):
  - **`ManyTx.pkl`** (primary multi-date cross-receiver benchmark; 150 Tx × 18 Rx × 4 days × 50 bursts): [Google Drive link](https://drive.google.com/file/d/17EnvGFoflJEh1xhFC8wx5fhCuPYhWt2l/view) (~2.5 GB zip / ~3.99 GB extracted)
  - **`SingleDay.pkl`** (used for the local DAR diagnostic in Section V-D): [Google Drive link](https://drive.google.com/file/d/1lWf9BuUZTSNcABVFWYoBT_-EH8ctXEcZ/view) (~1.0 GB zip / ~1.75 GB extracted)
- **Citation:** S. Hanna, S. Karunaratne, and D. Cabric, "WiSig: A Large-Scale WiFi Signal Dataset for Receiver and Channel Agnostic RF Fingerprinting," *IEEE Access*, vol. 10, pp. 22808–22818, 2022. DOI: [`10.1109/ACCESS.2022.3154790`](https://doi.org/10.1109/ACCESS.2022.3154790)
- **Exact Splits Used Here:**
  - Anti-shortcut window: first `256` raw uncompensated I/Q samples (`L = 256`, `eq_idx = 0`; `eq_idx = 1` only for the equalized DAR diagnostic).
  - Roster 1 (fit + primary held-out `1-1`, `1-19`): [`manifests/wisig_split_manifest.json`](manifests/wisig_split_manifest.json)
  - Roster 2 (independent replication across 4 held-out receivers `1-1`, `1-19`, `7-14`, `8-8`): [`manifests/wisig_independent_manifest.json`](manifests/wisig_independent_manifest.json)
  - Roster 3 (enrollment refresh): next deterministic block of 24 unused transmitters sorted by `SHA-256("tccn-independent-v1/" + tx_id)` as specified in Section IV-A.
  - Per-day zero-based packet slices: `[0:8]` enrollment (`M_e = 32`), `[10:26]` legitimate calibration (`64`/class), `[28:50]` test queries (`88`/Tx/Rx).

---

## 3. ROBUST-6G / RF Fingerprinting Migration (Public — Official External Links)

- **Official Zenodo Record (Open Access, CC BY 4.0):** <https://zenodo.org/records/14801935>
- **Persistent DOI:** [`https://doi.org/10.5281/zenodo.14801935`](https://doi.org/10.5281/zenodo.14801935) (Concept DOI: [`10.5281/zenodo.14436620`](https://doi.org/10.5281/zenodo.14436620))
- **Direct Archive Download:** [`rf_fingerprinting_migration.zip`](https://zenodo.org/api/records/14801935/files/rf_fingerprinting_migration.zip/content) (`4,112,114,010` bytes, MD5: `20fc3f4a2f17d6693f2bc77c1d370fc2`)
- **Citation:** C. Ayyıldız, F. E. Yıldız, and B. E. Süzek, "Data-Efficient Domain Adaptation for Receiver-Invariant Radio Frequency Fingerprinting Identification," in *Proc. Joint Eur. Conf. Netw. Commun. & 6G Summit (EuCNC/6G Summit)*, Málaga, Spain, 2026, pp. 34–39. DOI: [`10.1109/EuCNC/6GSummit68295.2026.11577304`](https://doi.org/10.1109/EuCNC/6GSummit68295.2026.11577304)
- **Exact Splits Used Here:**
  - Anti-shortcut window: fixed prefix `[0:576]` (`complex64`) excluding packet counter and CRC fields.
  - Transmitter & receiver splits (`T01`–`T10` fit, `T11`–`T18` dev, `T19`–`T24` known eval, `T25`–`T30` unknown eval; receivers `R01`, `R02`, `R03`): [`manifests/robust6g_split_manifest.json`](manifests/robust6g_split_manifest.json).

---

## 4. OSU LoRa Diff-Receivers Setup (Public — Official External Links)

- **Official NetSTAR Lab Portal (Oregon State University):** <https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/>
- **Direct Cross-Receiver Indoor Subdirectory (`Recv1` & `Recv2`, `IQ_1.dat`–`IQ_25.dat` + `.sigmf-meta`):** <https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Receivers_Setup/Diff_Receivers_Setup_Indoor_DiffTx/>
- **Citation:** A. Elmaghbub and B. Hamdaoui, "LoRa Device Fingerprinting in the Wild: Disclosing RF Data-Driven Fingerprint Sensitivity to Deployment Variability," *IEEE Access*, vol. 9, pp. 142893–142909, 2021. DOI: [`10.1109/ACCESS.2021.3121606`](https://doi.org/10.1109/ACCESS.2021.3121606)
- **Exact Splits Used Here:**
  - Anti-shortcut window: steady up-chirp slice `[64:-64]` (`L = 896`), multiplied by the conjugate reference chirp prior to computing `D(x)`.
  - Transmitter & receiver splits (devices `1`–`8` fit, `9`–`15` dev, `16`–`20` known eval, `21`–`25` unknown eval; receivers `Recv1`, `Recv2`): [`manifests/lora_split_manifest.json`](manifests/lora_split_manifest.json).
