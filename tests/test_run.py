"""Check experiment selection, report reuse, and bonus comparisons."""

from lib import experiment, run
from lib.summarize import summarize


def test_run(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []

    def report(config):
        calls.append(config["model"])
        metric = run.DATASETS[config["dataset"]]
        return {
            "time": 1,
            "metrics": {split: {metric: 0.5} for split in ("val", "test")},
        }

    monkeypatch.setattr(run.train_tabpack, "train", report)
    monkeypatch.setattr(run.train_kumo, "evaluate", report)
    for dataset in run.DATASETS:
        for model in (*run.MODELS, *run.BONUS_MODELS):
            experiment.create(
                tmp_path / "experiments" / dataset / model,
                {"dataset": dataset, "model": model, "device": "cpu"},
            )
    run.main()
    run.main()
    assert calls == list(run.MODELS) * 2
    run.main(tmp_path / "experiments/otto/kumo-medium", force=True)
    assert calls == [*run.MODELS, *run.MODELS, "kumo-medium"]
    run.main(bonus=True)
    assert calls == [*run.MODELS, *run.MODELS, "kumo-medium", *run.BONUS_MODELS * 2]


def test_summarize_uses_the_best_seed_zero_validation_baseline(tmp_path):
    winner, near_miss, wrong_seed = run.BONUS_MODELS
    for dataset, metric in run.DATASETS.items():
        other_baseline = 0.7 if dataset == "california" else 0.8
        results = {
            "tabpack-cosine": (0.8, 0),
            "tabpack-ple": (other_baseline, 0),
            winner: (0.65, 0),
            near_miss: (0.7, 0),
            wrong_seed: (0.1, 1),
        }
        for model, (val, seed) in results.items():
            path = experiment.create(tmp_path / dataset / model, {"seed": 0})
            experiment.finish(
                path,
                {
                    "seed": seed,
                    "time": 1,
                    "device": "cpu",
                    "metrics": {"val": {metric: val}, "test": {metric: 0.9}},
                },
            )

    summary = summarize(tmp_path)
    assert f"{winner}: california: -0.05 | otto: -0.15 | improves both" in summary
    assert f"{near_miss}: california: +0 | otto: -0.1 | criterion unmet" in summary
    assert f"{wrong_seed}: pending required seed-0 runs" in summary
    assert "0.900000" in summary
