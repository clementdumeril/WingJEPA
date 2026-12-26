"""Shared fixtures. The scripts and the C++ comparison are importable through `pythonpath` in pyproject.toml."""
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(1)                # the models are tiny: more threads only add overhead


@pytest.fixture(autouse=True)
def from_repository_root(monkeypatch):
    """The configs name each other relative to the repository root; the scripts may switch gradients off."""
    monkeypatch.chdir(ROOT)
    grad = torch.is_grad_enabled()
    yield
    torch.set_grad_enabled(grad)


@pytest.fixture(scope="session")
def prior():
    """Prior of the physics head: geometry of the advanced_plane, every aerodynamic coefficient at zero."""
    return json.load(open(ROOT / "configs/priors/advanced_plane_nul.json"))


@pytest.fixture(scope="session")
def small_data(tmp_path_factory):
    """(config file, dataset directory): 12 flights of 7 s written by scripts/generate_flights.py, half extreme aircraft."""
    import generate_flights
    d = tmp_path_factory.mktemp("data")
    cfg = yaml.safe_load(open(ROOT / "configs/data_advanced.yaml", encoding="utf-8"))
    cfg["aircraft"]["config"] = str(ROOT / cfg["aircraft"]["config"])
    cfg["sets"]["smoke"]["duration_s"] = 7        # the evaluations start one window every 5 s
    cfg["sim"]["warmup_s"] = 1
    yaml.safe_dump(cfg, open(d / "config.yaml", "w", encoding="utf-8"))
    run_script(generate_flights, "--config", d / "config.yaml", "--set", "smoke", "--shard", 0, "--n-shards", 1, "--out", d)
    return d / "config.yaml", d / cfg["name"]


def run_script(module, *args):
    """Call the main() of a script as from the command line."""
    argv, sys.argv = sys.argv, [module.__name__, *map(str, args)]
    try:
        module.main()
    finally:
        sys.argv = argv
