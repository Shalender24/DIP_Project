"""Unit and integration tests for WeatherGNN architecture, equivariance, and overfit."""

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.common.config import load_config
from src.common.seed import set_seed
from src.models.gnn import WeatherGNN


def test_config_inheritance():
    """Verify c0.yaml inherits base.yaml settings properly."""
    cfg = load_config("configs/c0.yaml")
    assert cfg["input_condition"] == "C0"
    assert "data" in cfg
    assert cfg["data"]["resolution"] == [64, 128]
    assert cfg["model"]["in_channels"] == 156


def test_seed_determinism():
    """Verify seed reproducibility."""
    import random

    set_seed(42)
    val1 = random.random()
    set_seed(42)
    val2 = random.random()
    assert val1 == val2


def test_model_instantiation_and_shapes():
    """Verify model forward pass shape and lack of NaNs for C0 (156) and C1/C2 (468)."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    for c_in in [156, 468]:
        model = WeatherGNN(
            in_channels=c_in,
            out_channels=78,
            hidden_dim=64,
            processor_layers=2,
            use_checkpointing=False,
        ).to(device)

        B = 2
        x = torch.randn(B, c_in, 64, 128, device=device)
        out = model(x)

        assert out.shape == (B, 78, 64, 128)
        assert not torch.isnan(out).any()
        assert not torch.isinf(out).any()


def test_parameter_audit_controlled_comparison():
    """Verify processor and decoder parameters are strictly identical across C0, C1, and C2."""
    m_c0 = WeatherGNN(in_channels=156, hidden_dim=256, processor_layers=6)
    m_c1 = WeatherGNN(in_channels=468, hidden_dim=256, processor_layers=6)
    m_c2 = WeatherGNN(in_channels=468, hidden_dim=256, processor_layers=6)

    bd_c0 = m_c0.get_parameter_breakdown()
    bd_c1 = m_c1.get_parameter_breakdown()
    bd_c2 = m_c2.get_parameter_breakdown()

    # Processor parameters must be 100% identical
    assert bd_c0["processor_params"] == bd_c1["processor_params"] == bd_c2["processor_params"]
    # Decoder parameters must be 100% identical
    assert bd_c0["decoder_total"] == bd_c1["decoder_total"] == bd_c2["decoder_total"]
    # Encoder G2M layer parameters must be 100% identical
    assert bd_c0["encoder_g2m_params"] == bd_c1["encoder_g2m_params"] == bd_c2["encoder_g2m_params"]

    # Only input projection differs
    assert bd_c0["encoder_input_params"] < bd_c1["encoder_input_params"]
    assert bd_c1["encoder_input_params"] == bd_c2["encoder_input_params"]


def test_initial_persistence_near_zero():
    """Verify model initialized with zero/near-zero output head predicts zero residual."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = WeatherGNN(in_channels=156, hidden_dim=64, processor_layers=2).to(device)
    x = torch.randn(2, 156, 64, 128, device=device)

    with torch.no_grad():
        out = model(x)

    # Initial residual should be near 0.0 (norm < 1e-5)
    assert out.norm().item() < 1e-5


def test_zonal_equivariance_smoke():
    """Verify that shifting longitude circularly produces approximately shifted outputs."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # Small model with small randomized weights to test spatial propagation
    model = WeatherGNN(in_channels=156, hidden_dim=64, processor_layers=2).to(device)
    nn.init.normal_(model.out_head[-1].weight, std=0.01)

    model.eval()
    B = 1
    shift = 4  # Shift by 4 grid cells in longitude (~11.25 degrees)
    x = torch.randn(B, 156, 64, 128, device=device)
    x_shifted = torch.roll(x, shifts=shift, dims=-1)

    with torch.no_grad():
        out1 = model(x)
        out2 = model(x_shifted)

    out1_shifted = torch.roll(out1, shifts=shift, dims=-1)
    # Cosine similarity along rolled longitude
    cos_sim = nn.functional.cosine_similarity(
        out1_shifted.reshape(-1), out2.reshape(-1), dim=0
    ).item()
    # On a discrete icosahedral mesh approximation, smoke test verifies positive directional correlation
    assert cos_sim > 0.0, f"Expected positive correlation under zonal shift, got {cos_sim}"


def test_single_batch_overfit():
    """Verify that model can overfit a single batch, reducing loss by > 95%."""
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = WeatherGNN(
        in_channels=156, hidden_dim=128, processor_layers=2, use_checkpointing=False
    ).to(device)
    nn.init.normal_(model.out_head[-1].weight, std=0.01)

    target_gen = WeatherGNN(
        in_channels=156, hidden_dim=128, processor_layers=2, use_checkpointing=False
    ).to(device)

    B = 1
    x = torch.randn(B, 156, 64, 128, device=device)
    with torch.no_grad():
        target = target_gen(x)

    optimizer = torch.optim.Adam(model.parameters(), lr=4e-3)
    criterion = nn.MSELoss()

    initial_loss = None
    for step in range(350):
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, target)
        loss.backward()
        optimizer.step()
        if step == 0:
            initial_loss = loss.item()

    final_loss = loss.item()
    reduction = (initial_loss - final_loss) / initial_loss
    assert reduction > 0.95, f"Loss reduction was {reduction * 100:.2f}%, expected > 95%"
