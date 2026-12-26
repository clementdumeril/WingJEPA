"""The scripts one after the other on 12 short flights: data, two optimizer steps, evaluation, closed loop. This checks
that they still fit together, not that the models are any good."""
import json

import closed_loop
import command_response
import eval_skyjepa
import numpy as np
import pytest
import train_a
from conftest import run_script

from wingjepa.data.windows import N_FEAT, features, load_set, window_starts
from wingjepa.eval.io import EXTREME, IN_RANGE

ARCH = ("--set smoke --H 11 --channels 8,8,16 --dilations 1,2,4 --z-dim 24 --aircraft-input 0 --action-encoder 1 --T 5 "
        "--steps1 2 --steps2 2 --warmup 1 --batch 16 --eval-every 1 --val-windows 32 --threads 1").split()


@pytest.fixture(scope="module")
def trained(small_data, tmp_path_factory):
    out = tmp_path_factory.mktemp("runs")
    prior = "configs/priors/advanced_plane_nul.json"
    for name, options in {"mlp": ["--mode", "mlp_direct"], "jepa": ["--mode", "jepa"],
                          "wingjepa": ["--mode", "c_jepa", "--prior", prior, "--trunk", str(out / "jepa")]}.items():
        train_a.main(["--data-dir", str(small_data[1]), "--out", str(out / name), *ARCH, *options])
    return [out / name for name in ("mlp", "jepa", "wingjepa")]


def test_simulated_flights(small_data):
    data, channels, meta = load_set(small_data[1], "smoke")
    X, alive, _ = features(data, channels)
    assert X.shape == (12, 140, N_FEAT) and np.isfinite(data).all()
    assert meta["trim_ok"].all() and meta["is_test_aircraft"].sum() == 6
    assert alive[:, 1:].all() and not alive[:, 0].any()               # no climb rate at the first step
    assert len(window_starts(alive, 31)) == 12 * (139 - 31 + 1)
    # the recorded climb rate is the backward difference of the altitude, as in flight: nothing from the future
    h = data[:, :, channels.index("h")]
    np.testing.assert_allclose(X[:, 1:, 8], np.diff(h, axis=1) / 0.05, rtol=1e-4, atol=1e-4)


def test_training_writes_a_run(trained):
    for run in trained:
        cfg, log = json.load(open(run / "config.json")), json.load(open(run / "log.json"))
        assert cfg["H"] == 11 and np.isfinite([r["val"] for r in log]).all()
        assert (run / "model.pt").exists() and not (run / "resume.pt").exists()


def test_evaluation_and_command_response(small_data, trained):
    config, data = small_data
    runs = [trained[0], trained[2]]                                   # one model without a latent, one with
    common = ["--data-dir", data, "--set", "smoke", "--models", *runs, "--threads", 1]
    run_script(eval_skyjepa, *common, "--horizon-s", 1, "--noise-levels", 0, 0.1, "--realistic-noise", 1)
    run_script(command_response, *common, "--config", config, "--horizon-s", 0.5, "--times", 0.5)
    for run in runs:
        errors = json.load(open(run / "eval_skyjepa_smoke.json"))
        response = json.load(open(run / "command_response.json"))
        for group in (IN_RANGE, EXTREME):
            assert len(errors[group]["position_rmse_m"]) == 20 and np.isfinite(errors[group]["position_rmse_m"]).all()
            assert set(errors[group]["noise_realistic"]["levels"]) == {"0", "1", "2", "4"}
            assert response[group]["elevator"]["q"]["0.5"]["true"] < 0         # elevator down, nose down


def test_closed_loop(small_data, trained, tmp_path):
    out, run = tmp_path / "flights.json", trained[2]
    run_script(closed_loop, "--config", small_data[0], "--controllers", "tecs", run, "--out", out, "--n-train", 1,
               "--n-test", 1, "--duration", 0.5, "--samples", 8, "--horizon", 5, "--device", "cpu")
    res = json.load(open(out))
    assert res["tecs"][EXTREME]["survival"] == 1.0
    assert set(res[str(run)]) >= {IN_RANGE, EXTREME}
