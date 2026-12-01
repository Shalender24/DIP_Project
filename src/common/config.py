"""Configuration loading with hierarchical inheritance support."""

from pathlib import Path
from typing import Any, Dict
try:
    import yaml
    _HAS_YAML = True
except ImportError:
    _HAS_YAML = False


def _simple_yaml_parse(text: str) -> Dict[str, Any]:
    """Basic fallback parser for simple key-value YAML when PyYAML is not installed."""
    data = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            k = k.strip()
            v = v.strip().strip("\"'")
            if v.isdigit():
                data[k] = int(v)
            elif v.lower() == "true":
                data[k] = True
            elif v.lower() == "false":
                data[k] = False
            else:
                data[k] = v
    return data



def _deep_update(base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively update a nested dictionary."""
    for key, value in update.items():
        if isinstance(value, dict) and key in base and isinstance(base[key], dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path, cli_overrides: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load a YAML configuration file, resolving `base_config` inheritance if present.

    Args:
        config_path: Path to the target YAML config.
        cli_overrides: Optional key-value dictionary to override config values.

    Returns:
        Consolidated dictionary of configuration parameters.
    """
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        if _HAS_YAML:
            cfg = yaml.safe_load(f) or {}
        else:
            cfg = _simple_yaml_parse(f.read())

    if "base_config" in cfg:
        raw_base = Path(cfg.pop("base_config"))
        if raw_base.is_file():
            base_path = raw_base
        elif (path.parent / raw_base).is_file():
            base_path = path.parent / raw_base
        else:
            base_path = raw_base
        base_cfg = load_config(base_path)
        cfg = _deep_update(base_cfg, cfg)

    if cli_overrides:
        for key, val in cli_overrides.items():
            keys = key.split(".")
            curr = cfg
            for k in keys[:-1]:
                curr = curr.setdefault(k, {})
            curr[keys[-1]] = val

    return cfg
