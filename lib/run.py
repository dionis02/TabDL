"""Run a single experiment, the required suite, or the bonus suite."""

import os
import subprocess
from pathlib import Path

import cyclopts
import torch

import train_kumo
import train_tabpack
from bonus_embeddings import BONUS_EMBEDDINGS
from lib import experiment

DATASETS = {"california": "rmse", "otto": "cross-entropy"}
MODELS = ("tabpack-cosine", "tabpack-ple", "kumo-medium")
BONUS_MODELS = tuple(f"tabpack-{name}" for name in BONUS_EMBEDDINGS)


def main(
    exp: Path | None = None,
    *,
    bonus: bool = False,
    colab: bool = False,
    force: bool = False,
):
    """Run the required suite by default. Give EXP or --bonus to select another run."""
    if exp is not None and bonus:
        raise ValueError("Give either an experiment path or --bonus")
    models = BONUS_MODELS if bonus else MODELS
    paths = (
        [exp]
        if exp is not None
        else [Path("experiments") / ds / model for ds in DATASETS for model in models]
    )

    if colab:
        paths = [path.resolve().relative_to(Path.cwd()) for path in paths]
        if any(
            len(path.parts) != 3 or path.parts[0] != "experiments" for path in paths
        ):
            raise ValueError(
                "--colab expects paths of the form experiments/DATASET/MODEL"
            )
        pending = [path for path in paths if force or not experiment.is_completed(path)]
        if pending:
            session = os.environ.get("COLAB_SESSION", "tabular-hw")
            subprocess.run(["sh", "lib/colab.sh", session, *pending], check=True)
        else:
            print("Already completed. Use --force to rerun.")
        return

    for index, path in enumerate(paths, start=1):
        print(f"[{index}/{len(paths)}] {path}", flush=True)
        metric = DATASETS[path.parent.name]
        config = experiment.load_config(path)
        if experiment.start(path, force=force):
            if path.name == "kumo-medium":
                report = train_kumo.evaluate(config)
            else:
                report = train_tabpack.train(config)

            device = torch.device(config["device"])
            report["device"] = (
                torch.cuda.get_device_name(device)
                if device.type == "cuda"
                else str(device)
            )
            if "seed" in config:
                report["seed"] = config["seed"]
            experiment.finish(path, report)
        else:
            report = experiment.load_report(path)

        val = report["metrics"]["val"][metric]
        test = report["metrics"]["test"][metric]
        print(
            f"{metric}: val={val:.5f}, test={test:.5f}, time={report['time']:.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    cyclopts.run(main)
