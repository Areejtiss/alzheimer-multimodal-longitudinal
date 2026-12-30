"""Command-line interface: ``alzprog <command> [--config f.yaml] [--set key=value ...]``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

from alzprog.config import load_config
from alzprog.utils import get_logger

log = get_logger("alzprog.cli")


def cmd_show_config(cfg: dict, args: argparse.Namespace) -> None:
    yaml.safe_dump(cfg, sys.stdout, sort_keys=False)


def cmd_generate_synthetic(cfg: dict, args: argparse.Namespace) -> None:
    from alzprog.data.synthetic import write_synthetic

    syn = cfg["data"]["synthetic"]
    path = write_synthetic(Path(cfg["data"]["processed_dir"]).parent / "raw" / "synthetic_adnimerge.csv",
                           syn["n_subjects"], syn["seed"])
    log.info("Wrote %s", path)


def cmd_etl(cfg: dict, args: argparse.Namespace) -> None:
    from alzprog.pipeline.etl import run_etl

    run_etl(cfg)


def _cohort(cfg: dict):
    from alzprog.pipeline.etl import run_etl

    return run_etl(cfg, write=False)


def cmd_train(cfg: dict, args: argparse.Namespace) -> None:
    from alzprog.training.cv import DeepSpec, run_deep_cv, summarize

    preds = run_deep_cv(_cohort(cfg), cfg, DeepSpec("mmln"))
    print(summarize(preds).to_string(index=False))


def cmd_baselines(cfg: dict, args: argparse.Namespace) -> None:
    import pandas as pd

    from alzprog.baselines import run_baseline_cv
    from alzprog.training.cv import summarize

    cohort = _cohort(cfg)
    preds = pd.concat([run_baseline_cv(cohort, cfg, kind, longitudinal=lon)
                       for kind in ("logreg", "hgb") for lon in (False, True)])
    print(summarize(preds).to_string(index=False))


def cmd_experiment(cfg: dict, args: argparse.Namespace) -> None:
    from alzprog.experiments.research_questions import run_experiments

    run_experiments(args.which, _cohort(cfg), cfg)


def cmd_demo(cfg: dict, args: argparse.Namespace) -> None:
    import importlib.util
    import subprocess

    if importlib.util.find_spec("streamlit") is None:
        sys.exit('The demo needs Streamlit: pip install -e ".[demo]"')
    app = Path(__file__).parent / "demo" / "app.py"
    forwarded = (["--config", args.config] if args.config else []) + [x for o in args.overrides for x in ("--set", o)]
    try:
        code = subprocess.call([sys.executable, "-m", "streamlit", "run", str(app), "--server.address", "localhost",
                                "--theme.base", "light", "--theme.primaryColor", "#257de0",
                                "--theme.paddingTop", "1rem", "--client.toolbarMode", "minimal", "--browser.gatherUsageStats", "false", "--", *forwarded])
    except KeyboardInterrupt:  # Ctrl+C is the normal way to stop the server
        code = 0
    sys.exit(code)


COMMANDS = {
    "show-config": (cmd_show_config, "Print the resolved configuration"),
    "generate-synthetic": (cmd_generate_synthetic, "Write a synthetic ADNIMERGE-like CSV to data/raw"),
    "etl": (cmd_etl, "Clean the source, build the cohort and labels, write parquet files"),
    "train": (cmd_train, "Cross-validate the default multimodal longitudinal network"),
    "baselines": (cmd_baselines, "Cross-validate logistic regression and gradient boosting"),
    "experiment": (cmd_experiment, "Run the RQ1 / RQ2 / RQ3 protocols"),
    "demo": (cmd_demo, "Open the interactive demo in the browser"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="alzprog", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, (_, help_text) in COMMANDS.items():
        p = sub.add_parser(name, help=help_text)
        p.add_argument("--config", default=None, help="YAML config (default: configs/default.yaml)")
        p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
        if name == "experiment":
            p.add_argument("which", choices=["rq1", "rq2", "rq3", "all"])
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    COMMANDS[args.command][0](cfg, args)


if __name__ == "__main__":
    main()
