"""Print a submission-ready text summary of completed experiments."""

from pathlib import Path

from lib import experiment
from lib.run import BONUS_MODELS, DATASETS, MODELS


def summarize(root: Path) -> str:
    lines = [
        "Tabular DL | experiment results",
        "Lower is better for RMSE and cross-entropy.",
    ]
    bonus_rows = {model: {} for model in BONUS_MODELS}
    for dataset, metric in DATASETS.items():
        lines.extend(
            [
                "",
                f"{dataset} ({metric})",
                f"{'model':<25} {'seed':>4} {'val':>12} {'test':>12} {'time (s)':>10}  device",
            ]
        )
        validation = {}
        for model in (*MODELS, *BONUS_MODELS):
            path = root / dataset / model
            if not experiment.is_completed(path):
                lines.append(f"{model:<25} pending")
                continue
            report = experiment.load_report(path)
            seed = report.get("seed")
            if seed is None:
                seed = experiment.load_config(path)["seed"]
            val = report["metrics"]["val"][metric]
            test = report["metrics"]["test"][metric]
            lines.append(
                f"{model:<25} {seed:>4} {val:12.6f} {test:12.6f} "
                f"{report['time']:10.1f}  {report['device']}"
            )
            if seed == 0:
                validation[model] = val

        baseline_names = ("tabpack-cosine", "tabpack-ple")
        if all(model in validation for model in baseline_names):
            best_baseline = min(validation[model] for model in baseline_names)
            for model, deltas in bonus_rows.items():
                if model in validation:
                    deltas[dataset] = validation[model] - best_baseline

    lines.extend(["", "Bonus, seed 0 | val difference from the best TabPack baseline"])
    for model, deltas in bonus_rows.items():
        if len(deltas) < len(DATASETS):
            status = "pending required seed-0 runs"
        elif all(delta < 0 for delta in deltas.values()):
            status = "improves both"
        else:
            status = "criterion unmet"
        values = [f"{ds}: {delta:+.6g}" for ds, delta in deltas.items()]
        lines.append(f"{model}: {' | '.join([*values, status])}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summarize(Path("experiments")))
