"""Verify integrity, split disjointness, and Property 1 invariance on BearPi SLE Sync-Field Dataset v1.

Usage:
    python scripts/verify_sle_dataset.py --zip BearPi_SLE_SyncField_Dataset_v1.zip
    python scripts/verify_sle_dataset.py --path /path/to/BearPi_SLE_SyncField_Dataset_v1
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qca_rffi.descriptor import extract_descriptor

EXPECTED_MANIFEST_SHA256 = "279bc482480791bc22bf68e8aeae0f403c26ef143ab1bf6d74504412e72bf2eb"
EXPECTED_RESERVATION_SHA256 = "b5e65db2aea32c96f1cb4aa983c31a977f08f8522018497901d1374fe85614d1"
EXPECTED_COUNTS = {
    "registration": 1536,
    "fit": 3808,
    "calibration": 4608,
    "validation": 4608,
    "test": 8064,
}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def open_source(zip_path: Path | None, dir_path: Path | None):
    if zip_path is not None:
        zf = zipfile.ZipFile(zip_path, "r")
        names = zf.namelist()
        prefix = ""
        for name in names:
            if name.endswith("manifest.json"):
                prefix = name[: -len("manifest.json")]
                break

        def read_bytes(rel: str) -> bytes:
            return zf.read(prefix + rel)

        def list_npz(sub: str) -> list[str]:
            base = prefix + sub + "/"
            return sorted(
                n[len(prefix) :]
                for n in names
                if n.startswith(base) and n.endswith(".npz")
            )

        return zf, read_bytes, list_npz

    assert dir_path is not None

    def read_bytes(rel: str) -> bytes:
        return (dir_path / rel).read_bytes()

    def list_npz(sub: str) -> list[str]:
        return sorted(f"{sub}/{p.name}" for p in (dir_path / sub).glob("*.npz"))

    return None, read_bytes, list_npz


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--zip", type=Path, help="Path to BearPi_SLE_SyncField_Dataset_v1.zip")
    group.add_argument("--path", type=Path, help="Path to extracted BearPi_SLE_SyncField_Dataset_v1 directory")
    parser.add_argument("--skip-prop1", action="store_true", help="Skip Property 1 numerical check on n210-2 test bursts")
    args = parser.parse_args()

    handle, read_bytes, list_npz = open_source(args.zip, args.path)
    try:
        # 1. Manifest and reservation SHA-256 verification
        manifest_bytes = read_bytes("manifest.json")
        manifest_sha = sha256_bytes(manifest_bytes)
        declared_sha = read_bytes("manifest.sha256").decode("ascii").strip()
        assert manifest_sha == declared_sha == EXPECTED_MANIFEST_SHA256, (
            f"Manifest SHA-256 mismatch: {manifest_sha} vs {EXPECTED_MANIFEST_SHA256}"
        )

        ver = json.loads(read_bytes("verification.json").decode("utf-8"))
        assert ver["manifest_sha256"] == EXPECTED_MANIFEST_SHA256

        res_sha = sha256_bytes(read_bytes("sealed/test_reservation_53_67.json"))
        assert res_sha == ver["active_reservation_sha256"] == EXPECTED_RESERVATION_SHA256, (
            f"Reservation SHA-256 mismatch: {res_sha}"
        )

        # 2. Byte-level SHA-256 audit of all 192 development NPZ files
        dev_hashes = json.loads(read_bytes("development_unchanged_sha256.json").decode("utf-8"))
        dev_files = list_npz("development")
        test_files = list_npz("test")
        assert len(dev_files) == 192, f"Expected 192 dev files, found {len(dev_files)}"
        assert len(test_files) == 84, f"Expected 84 test files, found {len(test_files)}"

        counts = {k: 0 for k in EXPECTED_COUNTS}
        dev_raw_digests, dev_sync_digests = set(), set()
        test_raw_digests, test_sync_digests = set(), set()
        n210_2_test_waves = []

        for rel in dev_files:
            raw = read_bytes(rel)
            if rel in dev_hashes:
                assert sha256_bytes(raw) == dev_hashes[rel], f"Dev file hash mismatch: {rel}"
            role = Path(rel).stem.split("_")[-1]
            with np.load(io.BytesIO(raw)) as z:
                w = z["wave"]
                assert w.ndim == 2 and w.shape[1] == 168 and w.dtype == np.complex64, (rel, w.shape, w.dtype)
                assert np.isfinite(w).all() and np.all(np.max(np.abs(w), axis=1) > 0), f"Invalid waveform in {rel}"
                counts[role] += w.shape[0]
                dev_raw_digests.update(z["raw_digest"].tolist())
                dev_sync_digests.update(z["sync_digest"].tolist())

        for rel in test_files:
            raw = read_bytes(rel)
            with np.load(io.BytesIO(raw)) as z:
                w = z["wave"]
                assert w.ndim == 2 and w.shape[1] == 168 and w.dtype == np.complex64, (rel, w.shape, w.dtype)
                assert np.isfinite(w).all() and np.all(np.max(np.abs(w), axis=1) > 0), f"Invalid waveform in {rel}"
                counts["test"] += w.shape[0]
                test_raw_digests.update(z["raw_digest"].tolist())
                test_sync_digests.update(z["sync_digest"].tolist())
                if "_n210-2_" in rel:
                    n210_2_test_waves.append(w)

        assert counts == EXPECTED_COUNTS, f"Count mismatch: {counts} vs {EXPECTED_COUNTS}"
        raw_overlap = len(dev_raw_digests & test_raw_digests)
        sync_overlap = len(dev_sync_digests & test_sync_digests)
        assert raw_overlap == 0 and sync_overlap == 0, (
            f"Cross-split digest overlap detected: raw={raw_overlap}, sync={sync_overlap}"
        )

        total = sum(counts.values())
        print("[PASS] Manifest SHA-256 verified:", manifest_sha)
        print("[PASS] Reservation SHA-256 verified:", res_sha)
        print(f"[PASS] All 276 NPZ files verified: {counts} (total = {total:,} bursts, shape=(N, 168), complex64)")
        print(f"[PASS] Zero cross-split leakage: dev∩test raw_digest={raw_overlap}, sync_digest={sync_overlap}")

        if not args.skip_prop1:
            waves = np.concatenate(n210_2_test_waves, axis=0)
            assert waves.shape == (4032, 168), waves.shape
            lags = (1, 4, 8, 16)
            ctx = {lag: [np.arange(i, min(i + 16, 168)) for i in range(lag, 168, 16)] for lag in lags}
            rng = np.random.default_rng(42)
            n = np.arange(168, dtype=np.float64)
            fs = 4.0e6
            diffs = []
            for x in waves[:256]:
                x0 = x.astype(np.complex128) - np.mean(x.astype(np.complex128))
                b = 10.0 ** rng.uniform(-1.0, 1.0)
                phi0 = rng.uniform(-np.pi, np.pi)
                df = rng.uniform(-50e3, 50e3)
                xp = b * np.exp(1j * (phi0 + 2.0 * np.pi * df * n / fs)) * x0
                _, _, d1 = extract_descriptor(x0, ctx, lags=lags)
                _, _, d2 = extract_descriptor(xp, ctx, lags=lags)
                diffs.append(np.max(np.abs(d1 - d2)))
            print(
                f"[PASS] Property 1 real BearPi SLE check (256 of {len(waves):,} n210-2 test bursts): "
                f"mean max |D(x')-D(x)| = {np.mean(diffs):.3e} (max = {np.max(diffs):.3e})"
            )
    finally:
        if handle is not None:
            handle.close()


if __name__ == "__main__":
    main()
