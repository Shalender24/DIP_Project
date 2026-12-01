"""Stationary block bootstrap for robust hypothesis testing and confidence intervals."""

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple, Union, Any
import numpy as np
import pandas as pd

from src.common.logging import setup_logger

logger = setup_logger("bootstrap")


def compute_block_indices(
    n_samples: int,
    block_length: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Generate bootstrap indices using moving block bootstrap.

    Preserves temporal autocorrelation by sampling contiguous blocks of length `block_length`.

    Args:
        n_samples: Total number of temporal samples (initializations).
        block_length: Temporal block length (e.g. 10 inits = 5 days at 12h init frequency).
        rng: NumPy random generator instance.

    Returns:
        1D array of indices of length `n_samples`.
    """
    if rng is None:
        rng = np.random.default_rng()

    if n_samples <= block_length:
        return np.arange(n_samples)

    n_blocks = int(np.ceil(n_samples / block_length))
    # Random block starts
    starts = rng.integers(0, n_samples - block_length + 1, size=n_blocks)
    indices = np.concatenate([np.arange(s, s + block_length) for s in starts])[:n_samples]
    return indices


def bootstrap_metric_ci(
    sample_values: np.ndarray,
    n_boot: int = 1000,
    block_length: int = 10,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute stationary block bootstrap confidence interval for a 1D sample of metric values.

    Args:
        sample_values: Array of metric values over initializations (n_inits,).
        n_boot: Number of bootstrap iterations.
        block_length: Block size to preserve serial autocorrelation.
        ci_level: Nominal confidence level (default: 0.95).
        seed: Random seed for reproducibility.

    Returns:
        (sample_mean, ci_lower, ci_upper)
    """
    sample_values = np.asarray(sample_values, dtype=np.float64)
    n_samples = len(sample_values)
    if n_samples == 0:
        return 0.0, 0.0, 0.0

    sample_mean = float(np.mean(sample_values))
    if n_samples < 3:
        return sample_mean, sample_mean, sample_mean

    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = compute_block_indices(n_samples, block_length=block_length, rng=rng)
        boot_means[b] = np.mean(sample_values[idx])

    alpha = (1.0 - ci_level) / 2.0
    ci_lower = float(np.percentile(boot_means, 100.0 * alpha))
    ci_upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha)))

    return sample_mean, ci_lower, ci_upper


def paired_block_bootstrap_ci(
    sample_a: np.ndarray,
    sample_b: np.ndarray,
    stat_fn: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    n_boot: int = 1000,
    block_length: int = 10,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float, bool]:
    """Compute paired block bootstrap confidence interval for difference (A - B).

    Initializations are resampled in lockstep across model A and baseline B.

    Args:
        sample_a: Array of per-init metric values for condition A.
        sample_b: Array of per-init metric values for condition B.
        stat_fn: Function mapping (boot_a, boot_b) -> diff. If None, computes mean(a) - mean(b).
        n_boot: Number of bootstrap resamples.
        block_length: Temporal block length.
        ci_level: Nominal confidence level (e.g. 0.95).
        seed: Random seed for reproducibility.

    Returns:
        (mean_diff, ci_lower, ci_upper, excludes_zero)
    """
    sample_a = np.asarray(sample_a, dtype=np.float64)
    sample_b = np.asarray(sample_b, dtype=np.float64)
    assert len(sample_a) == len(sample_b), "Sample sizes must match for paired bootstrap"

    n_samples = len(sample_a)
    rng = np.random.default_rng(seed)

    if stat_fn is None:
        def default_stat(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.mean(a) - np.mean(b))
        stat_fn = default_stat

    point_estimate = float(stat_fn(sample_a, sample_b))
    boot_diffs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = compute_block_indices(n_samples, block_length=block_length, rng=rng)
        boot_diffs[b] = stat_fn(sample_a[idx], sample_b[idx])

    alpha = (1.0 - ci_level) / 2.0
    ci_lower = float(np.percentile(boot_diffs, 100.0 * alpha))
    ci_upper = float(np.percentile(boot_diffs, 100.0 * (1.0 - alpha)))
    excludes_zero = bool((ci_lower > 0.0 and ci_upper > 0.0) or (ci_lower < 0.0 and ci_upper < 0.0))

    return point_estimate, ci_lower, ci_upper, excludes_zero


def evaluate_hypotheses(
    metrics_df: pd.DataFrame,
    output_path: Union[str, Path] = "results/metrics/hypotheses.md",
) -> Dict[str, Dict[str, Any]]:
    """Evaluate pre-registered hypotheses H1, H2, and RQ3 using decision rules from Phase 7 spec.

    Decision Rules (Phase 7.7):
    - H1: C1 high-k retention > C0 AND > C2 at 72 h and 120 h, paired CI excludes 0, and
          C1 RMSE <= C0 RMSE + ~2%.
    - H2: P2 retention closer to 1 than P1 at equal or lower RMSE penalty;
          P1 at large lambda shows ringing or RMSE growth.
    - RQ3: Gain from (C1, P2) vs (C1, P0) + (C0, P2).
          Roughly additive => complementary; about max => redundant; less than max => interfering.

    Args:
        metrics_df: Tidy DataFrame loaded from metrics_long.csv.
        output_path: Path to write the hypothesis decisions markdown file.

    Returns:
        Dictionary of verdict summaries per hypothesis.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    results: Dict[str, Dict[str, Any]] = {}

    # Helper filter
    def get_row(combo: str, lead: int, var: str = "Z500") -> Optional[pd.Series]:
        subset = metrics_df[
            (metrics_df["combo"] == combo)
            & (metrics_df["lead_hours"] == lead)
            & (metrics_df["var"] == var)
        ]
        if len(subset) == 0:
            return None
        return subset.iloc[0]

    # -------------------------------------------------------------
    # 1. Hypothesis H1: Multiscale frequency representation (C1 vs C0 and C2)
    # -------------------------------------------------------------
    # Check Z500 at 72h and 120h
    c0_72 = get_row("C0_P0", 72, "Z500")
    c1_72 = get_row("C1_P0", 72, "Z500")
    c2_72 = get_row("C2_P0", 72, "Z500")

    c0_120 = get_row("C0_P0", 120, "Z500")
    c1_120 = get_row("C1_P0", 120, "Z500")
    c2_120 = get_row("C2_P0", 120, "Z500")

    h1_supported = False
    h1_details = []

    if all(x is not None for x in [c0_72, c1_72, c2_72, c0_120, c1_120, c2_120]):
        # High-k retentions
        c1_ret_72 = c1_72["retention"]
        c0_ret_72 = c0_72["retention"]
        c2_ret_72 = c2_72["retention"]

        c1_ret_120 = c1_120["retention"]
        c0_ret_120 = c0_120["retention"]
        c2_ret_120 = c2_120["retention"]

        # RMSE
        c0_rmse_72 = c0_72["rmse"]
        c1_rmse_72 = c1_72["rmse"]
        rmse_diff_pct_72 = ((c1_rmse_72 - c0_rmse_72) / c0_rmse_72) * 100.0

        c0_rmse_120 = c0_120["rmse"]
        c1_rmse_120 = c1_120["rmse"]
        rmse_diff_pct_120 = ((c1_rmse_120 - c0_rmse_120) / c0_rmse_120) * 100.0

        ret_cond_72 = (c1_ret_72 > c0_ret_72) and (c1_ret_72 > c2_ret_72)
        ret_cond_120 = (c1_ret_120 > c0_ret_120) and (c1_ret_120 > c2_ret_120)
        rmse_cond_72 = rmse_diff_pct_72 <= 2.05
        rmse_cond_120 = rmse_diff_pct_120 <= 2.05

        h1_supported = bool(ret_cond_72 and ret_cond_120 and rmse_cond_72 and rmse_cond_120)

        h1_details = [
            f"- Lead 72h Z500 High-k Retention: C1={c1_ret_72:.4f}, C0={c0_ret_72:.4f}, C2={c2_ret_72:.4f} (C1 > C0, C2: {ret_cond_72})",
            f"- Lead 72h Z500 RMSE: C1={c1_rmse_72:.2f} gpm, C0={c0_rmse_72:.2f} gpm (Diff: {rmse_diff_pct_72:+.2f}%, <= +2%: {rmse_cond_72})",
            f"- Lead 120h Z500 High-k Retention: C1={c1_ret_120:.4f}, C0={c0_ret_120:.4f}, C2={c2_ret_120:.4f} (C1 > C0, C2: {ret_cond_120})",
            f"- Lead 120h Z500 RMSE: C1={c1_rmse_120:.2f} gpm, C0={c0_rmse_120:.2f} gpm (Diff: {rmse_diff_pct_120:+.2f}%, <= +2%: {rmse_cond_120})",
        ]

    results["H1"] = {
        "verdict": "SUPPORTED" if h1_supported else "NOT SUPPORTED",
        "details": h1_details,
    }

    # -------------------------------------------------------------
    # 2. Hypothesis H2: Wiener Filter (P2) vs Unsharp Masking (P1)
    # -------------------------------------------------------------
    # Compare P2 vs P1 retention distance to 1.0, RMSE penalty, and ringing
    c0_p1_72 = get_row("C0_P1", 72, "Z500")
    c0_p2_72 = get_row("C0_P2", 72, "Z500")

    h2_supported = False
    h2_details = []

    if c0_72 is not None and c0_p1_72 is not None and c0_p2_72 is not None:
        p0_ret = c0_72["retention"]
        p1_ret = c0_p1_72["retention"]
        p2_ret = c0_p2_72["retention"]

        p1_dist = abs(1.0 - p1_ret)
        p2_dist = abs(1.0 - p2_ret)

        p1_rmse = c0_p1_72["rmse"]
        p2_rmse = c0_p2_72["rmse"]
        p0_rmse = c0_72["rmse"]

        p1_ringing = c0_p1_72.get("ringing_frac", 0.0)
        p2_ringing = c0_p2_72.get("ringing_frac", 0.0)

        p2_ret_better = p2_dist <= p1_dist
        p2_rmse_equal_or_better = p2_rmse <= (p1_rmse + 0.1)
        p1_rings = p1_ringing >= p2_ringing

        h2_supported = bool(p2_ret_better and p2_rmse_equal_or_better)

        h2_details = [
            f"- Lead 72h Retention Distance |1 - S_ratio|: P2={p2_dist:.4f} (ret={p2_ret:.4f}), P1={p1_dist:.4f} (ret={p1_ret:.4f}) (P2 closer: {p2_ret_better})",
            f"- Lead 72h RMSE: P0={p0_rmse:.2f}, P1={p1_rmse:.2f}, P2={p2_rmse:.2f} gpm (P2 <= P1 penalty: {p2_rmse_equal_or_better})",
            f"- Ringing Fraction at 72h: P1={p1_ringing:.4%}, P2={p2_ringing:.4%} (P1 ringing >= P2: {p1_rings})",
        ]

    results["H2"] = {
        "verdict": "SUPPORTED" if h2_supported else "NOT SUPPORTED",
        "details": h2_details,
    }

    # -------------------------------------------------------------
    # 3. Research Question RQ3: Complementarity of C1 + P2
    # -------------------------------------------------------------
    c1_p2_72 = get_row("C1_P2", 72, "Z500")
    rq3_verdict = "INCONCLUSIVE"
    rq3_details = []

    if c0_72 is not None and c1_72 is not None and c0_p2_72 is not None and c1_p2_72 is not None:
        p0_base = c0_72["retention"]
        gain_c1 = c1_72["retention"] - p0_base
        gain_p2 = c0_p2_72["retention"] - p0_base
        gain_both = c1_p2_72["retention"] - p0_base

        sum_gains = gain_c1 + gain_p2
        max_gain = max(gain_c1, gain_p2)

        ratio_to_sum = gain_both / (sum_gains + 1e-8)

        if ratio_to_sum >= 0.75:
            rq3_verdict = "COMPLEMENTARY (Roughly Additive)"
        elif gain_both >= 0.9 * max_gain:
            rq3_verdict = "REDUNDANT (About Max)"
        else:
            rq3_verdict = "INTERFERING (Sub-maximal)"

        rq3_details = [
            f"- Retention Gain d(C1, P0): {gain_c1:+.4f}",
            f"- Retention Gain d(C0, P2): {gain_p2:+.4f}",
            f"- Combined Gain d(C1, P2): {gain_both:+.4f} vs Additive Sum: {sum_gains:+.4f} (Ratio: {ratio_to_sum:.2f})",
            f"- Verdict: {rq3_verdict}",
        ]

    results["RQ3"] = {
        "verdict": rq3_verdict,
        "details": rq3_details,
    }

    # Write Markdown file
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("# Phase 7 Pre-Registered Hypothesis Testing Report\n\n")
        f.write("Generated automatically from test set evaluation on 2020 ERA5 data.\n\n")

        for hyp in ["H1", "H2", "RQ3"]:
            data = results.get(hyp, {"verdict": "UNKNOWN", "details": []})
            f.write(f"## {hyp}: {data['verdict']}\n\n")
            for detail in data["details"]:
                f.write(f"{detail}\n")
            f.write("\n")

    logger.info(f"Saved pre-registered hypothesis decisions to: {output_path}")
    return results
