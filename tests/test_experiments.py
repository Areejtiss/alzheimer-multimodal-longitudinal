import pytest

from alzprog.cli import main
from alzprog.config import with_overrides
from alzprog.experiments.research_questions import run_experiments


@pytest.fixture()
def tiny_cfg(fast_cfg, tmp_path):
    return with_overrides(fast_cfg, train__epochs=2, eval__n_bootstrap=50, output_dir=str(tmp_path))


def test_all_research_questions_produce_reports(cohort, tiny_cfg, tmp_path):
    run_experiments("all", cohort, tiny_cfg)
    out = tmp_path / "synthetic"
    for name in ("rq1.md", "rq2.md", "rq3.md", "rq1_auc.png", "rq2_auc.png", "rq3_random_missing.png",
                 "rq1_predictions.parquet", "cohort.txt"):
        assert (out / name).exists(), name
    rq1 = (out / "rq1.md").read_text(encoding="utf-8")
    assert "multi:all vs uni:cog" in rq1 and "Complete cases" in rq1
    rq3 = (out / "rq3.md").read_text(encoding="utf-8")
    assert "without Cognition" in rq3 and "random:0.5" in rq3


def test_cli_show_config(capsys):
    main(["show-config", "--set", "train.epochs=3"])
    assert "epochs: 3" in capsys.readouterr().out
