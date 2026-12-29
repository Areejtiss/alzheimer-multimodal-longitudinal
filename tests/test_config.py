import pytest

from alzprog.config import load_config, with_overrides


def test_default_config_loads():
    cfg = load_config()
    assert cfg["cohort"]["horizon"] == 36
    assert cfg["model"]["temporal"] in {"gru", "transformer", "mean", "last"}


def test_cli_overrides_are_typed():
    cfg = load_config(overrides=["train.epochs=7", "eval.seeds=[1, 2]", "model.temporal=mean"])
    assert cfg["train"]["epochs"] == 7
    assert cfg["eval"]["seeds"] == [1, 2]
    assert cfg["model"]["temporal"] == "mean"


def test_unknown_key_rejected():
    with pytest.raises(KeyError):
        load_config(overrides=["train.epoch=7"])


def test_with_overrides_does_not_mutate():
    cfg = load_config()
    new = with_overrides(cfg, train__epochs=3)
    assert new["train"]["epochs"] == 3
    assert cfg["train"]["epochs"] == 150
