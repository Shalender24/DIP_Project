"""Phase 2 verification script: validates normalization stats, memmaps, and input representations."""

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch

from src.common.logging import setup_logger
from src.data.stats import load_stats, CHANNEL_NAMES
from src.data.dataset import WeatherDataset

logger = setup_logger("check_phase2")


def verify_phase2() -> bool:
    """Run validation checks on all Phase 2 artifacts."""
    logger.info("=" * 60)
    logger.info(" RUNNING PHASE 2 ACCEPTANCE CHECKS")
    logger.info("=" * 60)

    all_passed = True
    stats_path = Path("data/stats/state_stats.npz")
    c2_path = Path("data/stats/c2_mix.pt")
    processed_dir = Path("data/processed")

    # 1. Statistics file checks
    print("\n[1] Normalization Statistics (data/stats/state_stats.npz):")
    if not stats_path.exists():
        print("    -> FAIL: state_stats.npz does not exist!")
        return False

    stats = load_stats(stats_path)
    required_keys = ["mean", "std", "residual_std", "high_std", "lat_weights", "latitudes", "longitudes", "channel_names", "k_c"]
    missing_keys = [k for k in required_keys if k not in stats]
    if missing_keys:
        print(f"    -> FAIL: Missing keys in stats archive: {missing_keys}")
        all_passed = False
    else:
        print(f"    -> PASS: All required keys present {required_keys}")

    # Shape and finite checks
    n_ch = len(CHANNEL_NAMES)
    for k in ["mean", "std", "residual_std", "high_std"]:
        arr = stats[k]
        has_nan = np.isnan(arr).any()
        has_inf = np.isinf(arr).any()
        shape_ok = (arr.shape == (n_ch,))
        if shape_ok and not has_nan and not has_inf:
            print(f"    - {k:15s}: shape={arr.shape}, min={arr.min():.4f}, max={arr.max():.4f} [PASS]")
        else:
            print(f"    - {k:15s}: shape={arr.shape}, has_nan={has_nan}, has_inf={has_inf} [FAIL]")
            all_passed = False

    from src.common.config import load_config
    try:
        cfg = load_config("configs/base.yaml")
        exp_res = cfg.get("data", {}).get("resolution", [121, 240])
    except Exception:
        exp_res = [121, 240]
    n_lat, n_lon = exp_res[0], exp_res[1]

    lat_w = stats["lat_weights"]
    if lat_w.shape == (n_lat,) and np.isclose(np.mean(lat_w), 1.0, atol=1e-4) and (lat_w > 0).all():
        print(f"    - lat_weights    : shape={lat_w.shape}, mean={np.mean(lat_w):.4f} [PASS]")
    else:
        print(f"    - lat_weights    : FAIL (shape={lat_w.shape}, expected ({n_lat},), mean={np.mean(lat_w)})")
        all_passed = False

    # 2. C2b Mixing matrix checks
    print("\n[2] C2b Orthogonal Mixing Matrix (data/stats/c2_mix.pt):")
    if not c2_path.exists():
        print("    -> FAIL: c2_mix.pt does not exist!")
        all_passed = False
    else:
        c2_mat = torch.load(c2_path, weights_only=True)
        if c2_mat.shape == (312, 156):
            print(f"    - Shape: {c2_mat.shape} [PASS]")
        else:
            print(f"    - FAIL: Expected shape (312, 156), got {c2_mat.shape}")
            all_passed = False

    # 3. Processed array checks
    print("\n[3] Processed State Arrays (data/processed/):")
    expected_splits = {
        "train": 10232,
        "val": 2920,
        "test": 1464,
    }
    for split, exp_t in expected_splits.items():
        state_file = processed_dir / f"{split}_state.npy"
        times_file = processed_dir / f"{split}_times.npy"

        if not state_file.exists():
            print(f"    - {split:5s} state: MISSING ({state_file}) [FAIL]")
            all_passed = False
            continue

        mmap = np.load(state_file, mmap_mode="r")
        exp_shape = (exp_t, n_ch, n_lat, n_lon)
        shape_matches_full = (mmap.shape == exp_shape)
        shape_matches_spatial = (len(mmap.shape) == 4 and mmap.shape[1:] == (n_ch, n_lat, n_lon))
        if shape_matches_full or shape_matches_spatial:
            # Check a small slice for NaNs/Infs
            sample_slice = mmap[: min(10, mmap.shape[0])].astype(np.float32)
            has_nan = np.isnan(sample_slice).any()
            has_inf = np.isinf(sample_slice).any()
            max_abs = np.max(np.abs(sample_slice))
            if not has_nan and not has_inf and max_abs <= 10.05:
                tag = "[PASS: Full split]" if shape_matches_full else f"[PASS: Subset ({mmap.shape[0]} steps)]"
                print(f"    - {split:5s} state: shape={mmap.shape}, dtype={mmap.dtype}, max_abs={max_abs:.2f} {tag}")
            else:
                print(f"    - {split:5s} state: has_nan={has_nan}, has_inf={has_inf}, max_abs={max_abs} [FAIL]")
                all_passed = False
        else:
            print(f"    - {split:5s} state: spatial shape mismatch! Expected (..., {n_ch}, {n_lat}, {n_lon}), got {mmap.shape} [FAIL]")
            all_passed = False

        if times_file.exists():
            times_arr = np.load(times_file)
            print(f"    - {split:5s} times: len={len(times_arr)}, start={str(times_arr[0])[:16]}, end={str(times_arr[-1])[:16]} [PASS]")
        else:
            print(f"    - {split:5s} times: MISSING [FAIL]")
            all_passed = False

    # 4. Dataset class & input builders check
    print("\n[4] Dataset & Input Builder Channels:")
    ds_train_c0 = WeatherDataset(split="train", condition="C0")
    ds_train_c1 = WeatherDataset(split="train", condition="C1")
    ds_train_c2 = WeatherDataset(split="train", condition="C2")

    print(f"    - Train dataset length: {len(ds_train_c0)} (expected {expected_splits['train'] - 2})")

    batch_c0 = ds_train_c0[0]
    batch_c1 = ds_train_c1[0]
    batch_c2 = ds_train_c2[0]

    c0_ok = (batch_c0["input"].shape == (156, n_lat, n_lon))
    c1_ok = (batch_c1["input"].shape == (468, n_lat, n_lon))
    c2_ok = (batch_c2["input"].shape == (468, n_lat, n_lon))
    res_ok = (batch_c0["target_residual"].shape == (78, n_lat, n_lon))

    print(f"    - C0 Input Shape: {batch_c0['input'].shape} {'[PASS]' if c0_ok else '[FAIL]'}")
    print(f"    - C1 Input Shape: {batch_c1['input'].shape} {'[PASS]' if c1_ok else '[FAIL]'}")
    print(f"    - C2 Input Shape: {batch_c2['input'].shape} {'[PASS]' if c2_ok else '[FAIL]'}")
    print(f"    - Target Residual Shape: {batch_c0['target_residual'].shape} {'[PASS]' if res_ok else '[FAIL]'}")

    if not (c0_ok and c1_ok and c2_ok and res_ok):
        all_passed = False

    # 5. Security guard check
    print("\n[5] Security Guard Check (Test Split):")
    old_env = os.environ.get("ALLOW_TEST")
    try:
        if "ALLOW_TEST" in os.environ:
            del os.environ["ALLOW_TEST"]
        guard_triggered = False
        try:
            _ = WeatherDataset(split="test")
        except PermissionError:
            guard_triggered = True

        if guard_triggered:
            print("    - Guard without ALLOW_TEST=1: Raised PermissionError [PASS]")
        else:
            print("    - Guard without ALLOW_TEST=1: FAILED TO RAISE! [FAIL]")
            all_passed = False

        os.environ["ALLOW_TEST"] = "1"
        try:
            ds_test = WeatherDataset(split="test")
            print(f"    - Guard with ALLOW_TEST=1: Allowed access (len={len(ds_test)}) [PASS]")
        except Exception as e:
            print(f"    - Guard with ALLOW_TEST=1: Raised unexpected error: {e} [FAIL]")
            all_passed = False
    finally:
        if old_env is not None:
            os.environ["ALLOW_TEST"] = old_env
        elif "ALLOW_TEST" in os.environ:
            del os.environ["ALLOW_TEST"]

    print("\n" + "=" * 60)
    print(f" FINAL RESULT: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 60 + "\n")
    return all_passed


if __name__ == "__main__":
    success = verify_phase2()
    sys.exit(0 if success else 1)
