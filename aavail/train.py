"""Train, evaluate, and persist a model release from invoice JSON."""

import argparse
import json
from pathlib import Path

from .data import AGGREGATE, load_daily
from .model import BASELINE, MODEL_FILE, save_bundle, select_and_fit


def write_reports(bundle, predictions, directory: Path) -> None:
    from .visuals import comparison_plot

    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model_comparison.json").write_text(
        json.dumps(bundle.evaluation, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    comparison_plot(predictions[AGGREGATE], bundle.candidate, BASELINE,
                    directory / "model_comparison.png",
                    "Chronological holdout · all countries",
                    bundle.evaluation["holdout"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/source/cs-train"))
    parser.add_argument("--state", type=Path, default=Path("state"))
    parser.add_argument("--reports", type=Path)
    args = parser.parse_args()
    bundle, predictions = select_and_fit(load_daily(args.input))
    if args.reports is not None:
        write_reports(bundle, predictions, args.reports)
    save_bundle(bundle, args.state / MODEL_FILE)
    print(f"Selected {bundle.candidate} ({bundle.version}), trained through {bundle.trained_through.date()}")
    for name, score in bundle.evaluation["holdout"].items():
        validation = bundle.evaluation["validation"][name]["macro_normalized_rmse"]
        print(f"{name:<18} validation normalized RMSE {validation:.4f} | "
              f"holdout all-country RMSE {score['all_rmse']:.3f} | MAE {score['all_mae']:.3f}")


if __name__ == "__main__":
    main()
