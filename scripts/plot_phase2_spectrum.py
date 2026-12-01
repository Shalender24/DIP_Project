"""Compute and plot the zonal power spectrum diagnostic for Phase 2 cutoff selection."""

import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt

from src.common.config import load_config
from src.common.logging import setup_logger
from src.data.stats import load_stats, CHANNEL_NAMES
from src.spectra import compute_zonal_power_spectrum

logger = setup_logger("plot_spectrum")


def plot_phase2_spectrum(
    processed_dir: Path = Path("data/processed"),
    stats_path: Path = Path("data/stats/state_stats.npz"),
    output_fig: Path = Path("results/figures/phase2_spectrum.png"),
    k_c_default: int = 24,
    sample_subsample: int = 4,  # sample every 4th step for fast spectral computation
) -> None:
    """Generate zonal power spectrum plot across mid-latitudes for Z500, T850, and Q700."""
    logger.info("Generating Phase 2 Zonal Power Spectrum Diagnostic...")
    stats = load_stats(stats_path)
    lats = stats["latitudes"]
    channel_list = list(stats["channel_names"])

    # Locate channel indices
    t850_idx = channel_list.index("temperature_850")
    z500_idx = channel_list.index("geopotential_500")
    q700_idx = channel_list.index("specific_humidity_700")

    # Load train_state.npy memory-mapped
    train_state_path = processed_dir / "train_state.npy"
    if not train_state_path.exists():
        raise FileNotFoundError(f"Missing {train_state_path}. Please run preprocess.py first.")

    train_mmap = np.load(train_state_path, mmap_mode="r")
    T = train_mmap.shape[0]

    # Sample timesteps
    sample_indices = np.arange(0, T, sample_subsample)
    logger.info(f"Computing power spectra over {len(sample_indices)} training samples...")

    # Load and cast slices for target variables
    t850_samples = train_mmap[sample_indices, t850_idx].astype(np.float32)
    z500_samples = train_mmap[sample_indices, z500_idx].astype(np.float32)
    q700_samples = train_mmap[sample_indices, q700_idx].astype(np.float32)

    k_wavenumbers, p_t850 = compute_zonal_power_spectrum(t850_samples, latitudes=lats)
    _, p_z500 = compute_zonal_power_spectrum(z500_samples, latitudes=lats)
    _, p_q700 = compute_zonal_power_spectrum(q700_samples, latitudes=lats)

    # Plot
    output_fig.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))

    # Omit k=0 (DC component) for log-log plot
    k_plot = k_wavenumbers[1:]
    ax.loglog(k_plot, p_z500[1:], "o-", label="Z500 (Geopotential)", color="#1f77b4", linewidth=2, markersize=4)
    ax.loglog(k_plot, p_t850[1:], "s-", label="T850 (Temperature)", color="#d62728", linewidth=2, markersize=4)
    ax.loglog(k_plot, p_q700[1:], "^-", label="Q700 (Specific Humidity)", color="#2ca02c", linewidth=2, markersize=4)

    # Mark default cutoff k_c = 8
    ax.axvline(x=k_c_default, color="black", linestyle="--", linewidth=2, label=f"Default cutoff $k_c={k_c_default}$")

    # Mark ablation candidates 6, 10, 16
    for cand in [6, 10, 16]:
        ax.axvline(x=cand, color="gray", linestyle=":", alpha=0.7, label=f"Ablation candidate $k_c={cand}$" if cand == 6 else None)

    # Atmospheric turbulence slopes for reference (k^-3 enstrophy cascade, k^-5/3 energy cascade)
    k_ref = np.linspace(3, 30, 50)
    p_ref_3 = (k_ref ** -3.0) * (p_z500[5] * (5.0 ** 3.0))
    ax.loglog(k_ref, p_ref_3, "k-.", alpha=0.5, label=r"$k^{-3}$ Enstrophy cascade reference")

    ax.set_title("Zonal Power Spectrum in Mid-Latitudes (20°-70°) & Cutoff $k_c$", fontsize=13, fontweight="bold")
    ax.set_xlabel("Zonal Wavenumber $k$ (along Longitude)", fontsize=11)
    ax.set_ylabel("Power Spectrum (Arbitrary / Z-Score Units)", fontsize=11)
    ax.grid(True, which="both", ls="--", alpha=0.4)
    ax.legend(frameon=True, loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(output_fig, dpi=150)
    plt.close()
    logger.info(f"Saved diagnostic power spectrum figure to {output_fig}")


if __name__ == "__main__":
    cfg = load_config("configs/base.yaml")
    plot_phase2_spectrum(k_c_default=cfg["data"].get("k_c", 16))
