#!/usr/bin/env python3
"""Validate the completed FULL experiment and derive report assets.

Run only after the 36 training summaries and final experiment outputs exist.
The script never trains a model or evaluates a checkpoint. It refuses partial
evidence and writes no assets until all input consistency checks have passed.

Example from a packaged report directory:
    python build_full_assets.py --run-dir evidence/full_run

The default input is the sibling cnn_project_runs directory for this execution.
Outputs are generated/full_metrics.tex, generated/full_metrics.json, table
fragments in generated/, figures/full_learning_curves.pdf and .png, and the
full_mnist_all_curves and full_fashion_mnist_all_curves appendix PDF/PNG pairs.
All uncertainty summaries are sample standard deviations across three seeds,
not confidence intervals. Translation directions are averaged within a seed
before the mean and sample standard deviation across seeds are calculated.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN = (
    ROOT.parent / "cnn_project_runs" / "full_37ddbf694e_20261219T064553867690Z"
)
DATASETS = {"mnist": "MNIST", "fashion_mnist": "Fashion-MNIST"}
MODELS = {
    "mlp": "MLP",
    "cnn_max": "CNN max",
    "cnn_avg": "CNN average",
    "cnn_subsample": "CNN subsample",
    "cnn_max_gap": "CNN max GAP",
    "cnn_no_pool_gap": "CNN no pool GAP",
}
MODEL_MACROS = {
    "mlp": "MLP", "cnn_max": "CNNMax", "cnn_avg": "CNNAverage",
    "cnn_subsample": "CNNSubsample", "cnn_max_gap": "CNNMaxGAP",
    "cnn_no_pool_gap": "CNNNoPoolGAP",
}
DATASET_MACROS = {"mnist": "MNIST", "fashion_mnist": "Fashion"}
PARAMETERS = {
    "mlp": 44530, "cnn_max": 44426, "cnn_avg": 44426,
    "cnn_subsample": 44426, "cnn_max_gap": 15626, "cnn_no_pool_gap": 15626,
}
SEEDS = (0, 1, 2)
COMPARISONS = (
    ("cnn_max", "mlp"), ("cnn_max", "cnn_avg"),
    ("cnn_max", "cnn_subsample"), ("cnn_max_gap", "cnn_no_pool_gap"),
)
CORRECTNESS_GROUPS = (
    "Convolution matches independent NumPy reference",
    "Max/average pooling and subsampling match hand calculations",
    "Stable cross-entropy and padding mask",
    "Convolution gradient matches finite differences",
    "Adam first update matches the bias-corrected formula",
    "Shared convolution is translation-equivariant away from boundaries",
    "All model shapes/gradients are valid; parameter budgets are matched",
)
HISTORY_FIELDS = (
    "epoch", "train_probe_loss", "train_probe_accuracy", "val_loss",
    "val_accuracy", "online_train_loss", "epoch_seconds",
)
RESULT_FIELDS = (
    "dataset", "model", "seed", "parameters", "best_epoch", "best_val_loss",
    "test_loss", "test_accuracy", "test_n",
    "training_seconds_including_jit_and_validation",
)
ROBUST_FIELDS = (
    "dataset", "model", "seed", "condition", "kind", "severity", "dx", "dy",
    "noise_seed", "n", "accuracy", "loss", "accuracy_drop",
)


class EvidenceError(ValueError):
    """The recorded experiment is incomplete or internally inconsistent."""


def close(first, second) -> bool:
    return math.isclose(float(first), float(second), rel_tol=1e-9, abs_tol=1e-11)


def number(value) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise EvidenceError(f"Non-finite numeric value: {value!r}")
    return result


def integer(value) -> int:
    result = number(value)
    if not result.is_integer():
        raise EvidenceError(f"Expected an integer, found: {value!r}")
    return int(result)


def stats(values) -> dict:
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (len(SEEDS),) or not np.isfinite(array).all():
        raise EvidenceError("A seed summary must contain three finite values.")
    return {
        "mean": float(array.mean()),
        "sample_sd": float(array.std(ddof=1)),
        "n_seeds": len(SEEDS),
        "per_seed": {str(seed): float(value) for seed, value in zip(SEEDS, array)},
    }


def formatted(value, digits=2, signed=False) -> str:
    value = float(value)
    if round(value, digits) == 0:
        value = 0.0
    return format(value, ("+" if signed else "") + f".{digits}f")


def pm(summary, digits=2, signed=False) -> str:
    return (
        r"\ensuremath{" + formatted(summary["mean"], digits, signed)
        + r" \pm " + formatted(summary["sample_sd"], digits) + "}"
    )


class Evidence:
    def __init__(self, directory: Path):
        self.directory = directory
        self.hashes: dict[str, str] = {}
        self.checks: list[dict] = []

    def check(self, name: str, condition: bool, detail=None) -> None:
        record = {"name": name, "passed": bool(condition)}
        if detail is not None:
            record["detail"] = detail
        self.checks.append(record)
        if not condition:
            raise EvidenceError(f"{name}: {detail}")

    def read_bytes(self, relative: str) -> bytes:
        path = self.directory / relative
        if not path.is_file():
            raise EvidenceError(f"Required evidence is missing: {relative}")
        data = path.read_bytes()
        self.hashes[relative] = hashlib.sha256(data).hexdigest()
        return data

    def json(self, relative: str):
        return json.loads(self.read_bytes(relative).decode("utf-8"))

    def csv(self, relative: str, required=()) -> list[dict[str, str]]:
        reader = csv.DictReader(io.StringIO(self.read_bytes(relative).decode("utf-8")))
        self.check(
            relative + ": CSV schema",
            set(required).issubset(reader.fieldnames or []),
            {"required": list(required), "actual": reader.fieldnames},
        )
        rows = list(reader)
        self.check(
            relative + ": complete CSV rows",
            bool(rows) and all(
                None not in row and all(value is not None for value in row.values())
                for row in rows
            ),
        )
        return rows

    def npz(self, relative: str) -> dict[str, np.ndarray]:
        with np.load(io.BytesIO(self.read_bytes(relative)), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}


def require_complete_summaries(evidence: Evidence) -> None:
    expected = {
        f"{dataset}/{model}_seed{seed}/summary.json"
        for dataset in DATASETS for model in MODELS for seed in SEEDS
    }
    actual = {
        path.relative_to(evidence.directory).as_posix()
        for path in evidence.directory.glob("*/*_seed*/summary.json")
    }
    evidence.check(
        "36 completed training summaries exist",
        actual == expected,
        {"found": len(actual), "expected": 36, "missing": sorted(expected - actual),
         "unexpected": sorted(actual - expected)},
    )


def checkpoint_shapes(model: str) -> dict[str, tuple]:
    if model == "mlp":
        layers = {"fc1": (784, 56), "fc2": (56, 10)}
    else:
        head_input = 16 if model in ("cnn_max_gap", "cnn_no_pool_gap") else 256
        layers = {
            "conv1": (5, 5, 1, 6), "conv2": (5, 5, 6, 16),
            "fc1": (head_input, 120), "fc2": (120, 84), "fc3": (84, 10),
        }
    shapes = {}
    for name, shape in layers.items():
        shapes[name + "__w"] = shape
        shapes[name + "__b"] = (shape[-1],)
    return shapes


def validate_indices(evidence: Evidence, config: dict) -> dict:
    records = {}
    for dataset in DATASETS:
        split = evidence.npz(f"{dataset}_split_indices.npz")
        evaluation = evidence.npz(f"{dataset}_evaluation_indices.npz")
        evidence.check(dataset + ": split keys", set(split) == {"train", "validation", "test"})
        evidence.check(
            dataset + ": evaluation-index keys",
            set(evaluation) == {"train_probe", "robustness"},
        )
        specifications = [
            ("train", split["train"], config["train_n"], 60000),
            ("validation", split["validation"], config["val_n"], 60000),
            ("test", split["test"], config["test_n"], 10000),
            ("train_probe", evaluation["train_probe"], config["train_probe_n"], config["train_n"]),
            ("robustness", evaluation["robustness"], config["robustness_n"], config["test_n"]),
        ]
        for name, array, count, bound in specifications:
            evidence.check(
                f"{dataset}: {name} unique valid indices",
                array.shape == (count,)
                and np.issubdtype(array.dtype, np.integer)
                and np.unique(array).size == count
                and int(array.min()) >= 0 and int(array.max()) < bound,
                {"n": int(array.size), "expected": count, "index_upper_bound": bound},
            )
        evidence.check(
            dataset + ": disjoint training and validation indices",
            np.intersect1d(split["train"], split["validation"]).size == 0,
        )
        evidence.check(
            dataset + ": complete official training partition",
            np.array_equal(
                np.sort(np.concatenate([split["train"], split["validation"]])),
                np.arange(60000),
            ),
        )
        evidence.check(
            dataset + ": all official test examples",
            np.array_equal(np.sort(split["test"]), np.arange(10000)),
        )
        manifest = evidence.json(f"{dataset}_data_manifest.json")
        expected_names = {
            "train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
            "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz",
        }
        evidence.check(
            dataset + ": four recorded dataset hashes",
            len(manifest) == 4
            and {row["filename"] for row in manifest} == expected_names
            and all(re.fullmatch("[0-9a-f]{64}", row["sha256"]) for row in manifest),
        )
        records[dataset] = {
            "training_n": int(split["train"].size),
            "validation_n": int(split["validation"].size),
            "clean_test_n": int(split["test"].size),
            "training_probe_n": int(evaluation["train_probe"].size),
            "robustness_n": int(evaluation["robustness"].size),
            "robustness_indices_are_positions_in_saved_test_order": True,
            "data_manifest": manifest,
        }
    return records


def expected_conditions(config: dict) -> dict:
    conditions = {
        "clean": {"kind": "clean", "severity": 0.0, "dx": 0, "dy": 0, "noise_seed": -1}
    }
    for radius in (1, 2):
        for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
            conditions[f"shift_dx{dx}_dy{dy}"] = {
                "kind": "translation", "severity": float(radius),
                "dx": dx, "dy": dy, "noise_seed": -1,
            }
    for index, sigma in enumerate(config["noise_sigmas"]):
        conditions[f"noise_sigma{sigma:.2f}"] = {
            "kind": "noise", "severity": float(sigma), "dx": 0, "dy": 0,
            "noise_seed": config["eval_seed"] + 100 + index,
        }
    return conditions


def collect_evidence(evidence: Evidence) -> dict:
    require_complete_summaries(evidence)
    config = evidence.json("config.json")
    for field, value in {
        "mode": "full", "train_n": 55000, "val_n": 5000, "test_n": 10000,
        "epochs": 15, "train_probe_n": 5000, "robustness_n": 2000,
        "batch_size": 128, "learning_rate": 0.001,
        "split_seed": 2026, "eval_seed": 3107,
    }.items():
        evidence.check("FULL configuration: " + field, config.get(field) == value)
    evidence.check("FULL seeds", config.get("seeds") == list(SEEDS))
    evidence.check("FULL datasets", config.get("datasets") == list(DATASETS))
    evidence.check("FULL models", config.get("models") == list(MODELS))
    evidence.check("FULL noise levels", config.get("noise_sigmas") == [0.05, 0.1, 0.2])
    environment = evidence.json("environment.json")
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    evidence.check("configuration hash agrees with runtime record", environment["config_id"] == config_id)
    evidence.check(
        "final runtime record",
        bool(environment.get("run_started_utc"))
        and bool(environment.get("backend"))
        and bool(environment.get("devices"))
        and all(environment.get("versions", {}).get(k) for k in ("jax", "jaxlib", "numpy", "matplotlib")),
    )
    correctness = evidence.json("correctness_checks.json")
    evidence.check(
        "seven recorded correctness groups passed",
        correctness.get("passed") == list(CORRECTNESS_GROUPS)
        and not correctness.get("failed"),
    )
    index_records = validate_indices(evidence, config)
    raw_results = evidence.csv("results_per_seed.csv", RESULT_FIELDS)
    expected_runs = {
        (dataset, model, seed) for dataset in DATASETS for model in MODELS for seed in SEEDS
    }
    results = {
        (row["dataset"], row["model"], integer(row["seed"])): row for row in raw_results
    }
    evidence.check(
        "36 unique FULL result rows",
        len(raw_results) == 36 and set(results) == expected_runs,
        len(raw_results),
    )
    histories, per_run, per_run_lookup = {}, [], {}
    epoch_total = 0
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                key = (dataset, model, seed)
                relative = f"{dataset}/{model}_seed{seed}"
                saved = evidence.json(relative + "/summary.json")
                raw = results[key]
                evidence.check(
                    relative + ": result row agrees with saved summary",
                    all(
                        raw[field] == saved[field] if field in ("dataset", "model")
                        else close(raw[field], saved[field])
                        for field in RESULT_FIELDS
                    ),
                )
                history = [
                    {field: integer(row[field]) if field == "epoch" else number(row[field])
                     for field in HISTORY_FIELDS}
                    for row in evidence.csv(relative + "/history.csv", HISTORY_FIELDS)
                ]
                evidence.check(
                    relative + ": complete ordered 15-epoch history",
                    [row["epoch"] for row in history] == list(range(1, 16)),
                )
                evidence.check(
                    relative + ": valid history metrics",
                    all(
                        all(row[f] >= 0 for f in ("train_probe_loss", "val_loss", "online_train_loss", "epoch_seconds"))
                        and 0 <= row["train_probe_accuracy"] <= 1
                        and 0 <= row["val_accuracy"] <= 1
                        for row in history
                    ),
                )
                best = min(history, key=lambda row: row["val_loss"])
                evidence.check(
                    relative + ": first minimum-validation-loss checkpoint",
                    integer(raw["best_epoch"]) == best["epoch"]
                    and close(raw["best_val_loss"], best["val_loss"]),
                )
                test_accuracy = number(raw["test_accuracy"])
                test_n = integer(raw["test_n"])
                evidence.check(
                    relative + ": valid clean-test metrics and sample count",
                    test_n == config["test_n"]
                    and 0 <= test_accuracy <= 1
                    and number(raw["test_loss"]) >= 0
                    and abs(test_accuracy * test_n - round(test_accuracy * test_n)) < 1e-7
                    and number(raw["training_seconds_including_jit_and_validation"]) > 0,
                )
                checkpoint = evidence.npz(relative + "/best_params.npz")
                shapes = checkpoint_shapes(model)
                evidence.check(
                    relative + ": finite checkpoint with expected shapes and parameter count",
                    set(checkpoint) == set(shapes)
                    and all(
                        checkpoint[name].shape == shape
                        and np.issubdtype(checkpoint[name].dtype, np.floating)
                        and np.isfinite(checkpoint[name]).all()
                        for name, shape in shapes.items()
                    )
                    and sum(array.size for array in checkpoint.values()) == PARAMETERS[model]
                    and integer(raw["parameters"]) == PARAMETERS[model],
                )
                record = {
                    "dataset": dataset, "model": model, "seed": seed,
                    "parameters": PARAMETERS[model], "best_epoch": best["epoch"],
                    "best_validation_loss": best["val_loss"],
                    "training_probe_accuracy_percent": 100 * best["train_probe_accuracy"],
                    "validation_accuracy_percent": 100 * best["val_accuracy"],
                    "test_accuracy_percent": 100 * test_accuracy,
                    "test_accuracy_fraction": test_accuracy,
                    "test_correct": round(test_accuracy * test_n),
                    "test_loss": number(raw["test_loss"]), "test_n": test_n,
                    "training_seconds_including_jit_and_validation": number(
                        raw["training_seconds_including_jit_and_validation"]
                    ),
                    "history": relative + "/history.csv",
                    "checkpoint": relative + "/best_params.npz",
                }
                per_run.append(record)
                per_run_lookup[key] = record
                histories[key] = history
                epoch_total += len(history)
    evidence.check("540 recorded training epochs", epoch_total == 540, epoch_total)

    clean_summary = []
    clean_lookup = {}
    learning_curves = {}
    for dataset in DATASETS:
        learning_curves[dataset] = {}
        for model in MODELS:
            runs = [per_run_lookup[(dataset, model, seed)] for seed in SEEDS]
            summary = {
                "dataset": dataset, "model": model, "parameters": PARAMETERS[model],
                "test_n_per_seed": config["test_n"], "n_seeds": len(SEEDS),
                "test_accuracy_percent": stats([row["test_accuracy_percent"] for row in runs]),
                "test_loss": stats([row["test_loss"] for row in runs]),
                "training_probe_accuracy_percent_at_selected_epoch": stats(
                    [row["training_probe_accuracy_percent"] for row in runs]
                ),
                "validation_accuracy_percent_at_selected_epoch": stats(
                    [row["validation_accuracy_percent"] for row in runs]
                ),
                "best_validation_loss": stats([row["best_validation_loss"] for row in runs]),
                "selected_epochs": {str(row["seed"]): row["best_epoch"] for row in runs},
            }
            clean_summary.append(summary)
            clean_lookup[(dataset, model)] = summary
            curves = {"epoch": list(range(1, 16)), "seeds": list(SEEDS)}
            for metric in ("train_probe_loss", "val_loss", "train_probe_accuracy", "val_accuracy"):
                values = np.asarray(
                    [[row[metric] for row in histories[(dataset, model, seed)]] for seed in SEEDS],
                    dtype=np.float64,
                )
                curves[metric] = {
                    "mean": values.mean(axis=0).tolist(),
                    "sample_sd": values.std(axis=0, ddof=1).tolist(),
                    "per_seed": {str(seed): values[i].tolist() for i, seed in enumerate(SEEDS)},
                }
            learning_curves[dataset][model] = curves
    saved_clean = evidence.csv(
        "results_summary.csv",
        ("dataset", "model", "parameters", "seeds", "test_accuracy_mean", "test_accuracy_std", "test_loss_mean"),
    )
    saved_clean_lookup = {(r["dataset"], r["model"]): r for r in saved_clean}
    evidence.check(
        "12 unique saved clean summaries",
        len(saved_clean) == 12 and set(saved_clean_lookup) == set(clean_lookup),
    )
    for key, measured in clean_lookup.items():
        saved = saved_clean_lookup[key]
        evidence.check(
            "/".join(key) + ": recomputed clean mean and sample SD agree",
            integer(saved["parameters"]) == measured["parameters"]
            and integer(saved["seeds"]) == len(SEEDS)
            and close(100 * number(saved["test_accuracy_mean"]), measured["test_accuracy_percent"]["mean"])
            and close(100 * number(saved["test_accuracy_std"]), measured["test_accuracy_percent"]["sample_sd"])
            and close(saved["test_loss_mean"], measured["test_loss"]["mean"]),
        )

    conditions = expected_conditions(config)
    raw_robustness = evidence.csv("robustness_per_seed.csv", ROBUST_FIELDS)
    robustness = []
    for row in raw_robustness:
        converted = {field: row[field] for field in ("dataset", "model", "condition", "kind")}
        converted.update({field: integer(row[field]) for field in ("seed", "dx", "dy", "noise_seed", "n")})
        converted.update({field: number(row[field]) for field in ("severity", "accuracy", "loss", "accuracy_drop")})
        robustness.append(converted)
    robust_lookup = {
        (r["dataset"], r["model"], r["seed"], r["condition"]): r for r in robustness
    }
    expected_robustness = {(*key, condition) for key in expected_runs for condition in conditions}
    evidence.check(
        "432 complete unique robustness evaluations",
        len(robustness) == 432 and set(robust_lookup) == expected_robustness,
        len(robustness),
    )
    for row in robustness:
        key = (row["dataset"], row["model"], row["seed"])
        clean = robust_lookup[(*key, "clean")]
        condition = conditions[row["condition"]]
        evidence.check(
            "/".join(map(str, (*key, row["condition"]))) + ": matched-subset robustness evidence",
            all(row[field] == value for field, value in condition.items())
            and row["n"] == config["robustness_n"]
            and 0 <= row["accuracy"] <= 1 and row["loss"] >= 0
            and abs(row["accuracy"] * row["n"] - round(row["accuracy"] * row["n"])) < 1e-7
            and close(row["accuracy_drop"], clean["accuracy"] - row["accuracy"]),
        )
    robustness_by_seed = []
    robustness_summary = []
    robust_summary_lookup = {}
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                key = (dataset, model, seed)
                selected = [r for r in robustness if (r["dataset"], r["model"], r["seed"]) == key]
                clean = robust_lookup[(*key, "clean")]
                robustness_by_seed.append({
                    "dataset": dataset, "model": model, "seed": seed,
                    "evaluation_n": clean["n"],
                    "clean_accuracy_percent": 100 * clean["accuracy"],
                    "translation_mean_drop_pp": {
                        str(radius): 100 * float(np.mean([
                            r["accuracy_drop"] for r in selected
                            if r["kind"] == "translation" and r["severity"] == radius
                        ])) for radius in (1, 2)
                    },
                    "noise_drop_pp": {
                        f"{sigma:.2f}": 100 * robust_lookup[(*key, f"noise_sigma{sigma:.2f}")]["accuracy_drop"]
                        for sigma in config["noise_sigmas"]
                    },
                })
            for kind, levels in (
                ("translation", (0.0, 1.0, 2.0)),
                ("noise", (0.0, *config["noise_sigmas"])),
            ):
                for severity in levels:
                    per_seed = []
                    for seed in SEEDS:
                        selected = [
                            r["accuracy_drop"] for r in robustness
                            if (r["dataset"], r["model"], r["seed"]) == (dataset, model, seed)
                            and r["kind"] == ("clean" if severity == 0 else kind)
                            and r["severity"] == severity
                        ]
                        expected_n = 4 if kind == "translation" and severity else 1
                        evidence.check(
                            f"{dataset}/{model}/{seed}/{kind}/{severity}: condition count before seed averaging",
                            len(selected) == expected_n,
                        )
                        per_seed.append(100 * float(np.mean(selected)))
                    aggregate = {
                        "dataset": dataset, "model": model, "kind": kind,
                        "severity": float(severity), "evaluation_n_per_seed": config["robustness_n"],
                        "accuracy_drop_pp": stats(per_seed),
                    }
                    robustness_summary.append(aggregate)
                    robust_summary_lookup[(dataset, model, kind, float(severity))] = aggregate
    saved_robust = evidence.csv(
        "robustness_summary.csv",
        ("dataset", "model", "kind", "severity", "accuracy_drop_mean", "accuracy_drop_std", "seeds"),
    )
    saved_robust_lookup = {
        (r["dataset"], r["model"], r["kind"], number(r["severity"])): r for r in saved_robust
    }
    evidence.check(
        "84 unique saved robustness summaries",
        len(saved_robust) == 84 and set(saved_robust_lookup) == set(robust_summary_lookup),
    )
    for key, measured in robust_summary_lookup.items():
        saved = saved_robust_lookup[key]
        evidence.check(
            "/".join(map(str, key)) + ": recomputed robustness mean and sample SD agree",
            integer(saved["seeds"]) == len(SEEDS)
            and close(100 * number(saved["accuracy_drop_mean"]), measured["accuracy_drop_pp"]["mean"])
            and close(100 * number(saved["accuracy_drop_std"]), measured["accuracy_drop_pp"]["sample_sd"]),
        )

    paired_comparisons = []
    for dataset in DATASETS:
        for first, second in COMPARISONS:
            differences = [
                100 * (
                    per_run_lookup[(dataset, first, seed)]["test_accuracy_fraction"]
                    - per_run_lookup[(dataset, second, seed)]["test_accuracy_fraction"]
                )
                for seed in SEEDS
            ]
            paired_comparisons.append({
                "dataset": dataset, "first_model": first, "second_model": second,
                "test_n_per_seed": config["test_n"],
                "accuracy_difference_pp": stats(differences),
            })
    saved_pairs = evidence.csv(
        "paired_architecture_comparisons.csv",
        ("dataset", "first_model", "second_model", "accuracy_difference_pp_mean", "accuracy_difference_pp_std", "seeds"),
    )
    saved_pair_lookup = {
        (r["dataset"], r["first_model"], r["second_model"]): r for r in saved_pairs
    }
    evidence.check(
        "eight saved paired comparisons",
        len(saved_pairs) == 8
        and set(saved_pair_lookup) == {
            (r["dataset"], r["first_model"], r["second_model"]) for r in paired_comparisons
        },
    )
    for measured in paired_comparisons:
        key = (measured["dataset"], measured["first_model"], measured["second_model"])
        saved = saved_pair_lookup[key]
        evidence.check(
            "/".join(key) + ": paired clean-test differences agree",
            integer(saved["seeds"]) == len(SEEDS)
            and close(saved["accuracy_difference_pp_mean"], measured["accuracy_difference_pp"]["mean"])
            and close(saved["accuracy_difference_pp_std"], measured["accuracy_difference_pp"]["sample_sd"]),
        )
    return {
        "schema_version": 1, "generator": Path(__file__).name,
        "config_id": config_id, "run_started_utc": environment["run_started_utc"],
        "run_identity": f"full_{config_id}_{environment['run_started_utc']}",
        "config": config, "environment": environment,
        "counts": {
            "training_runs": len(per_run), "recorded_epoch_rows": epoch_total,
            "robustness_evaluations": len(robustness),
            "clean_model_summaries": len(clean_summary),
            "robustness_model_severity_summaries": len(robustness_summary),
            "paired_comparisons": len(paired_comparisons),
            "correctness_groups_passed": len(correctness["passed"]),
        },
        "data_indices": index_records,
        "correctness_groups": correctness["passed"],
        "metric_definitions": {
            "test_accuracy_percent": "100 times correct predictions / 10000 official test examples, using each run's validation-selected checkpoint.",
            "sample_sd": "Sample standard deviation across seeds 0, 1, 2, calculated with ddof=1; not a confidence interval.",
            "best_epoch": "First epoch attaining the minimum validation cross-entropy within the fixed 15-epoch budget; no early stopping.",
            "training_probe": "Fixed 5000-example subset of the training split; probe curves are not online training loss or full-training-set measurements.",
            "accuracy_drop_pp": "100 times clean-subset accuracy minus perturbed accuracy, using the exact same 2000 test examples; not a relative percentage decrease.",
            "translation": "Average the four cardinal-direction drops within each training seed first, then compute the three-seed mean and sample SD.",
            "noise": "Gaussian noise at the configured sigma, clipped to [0,1]; recorded noise seeds are identical across models and training seeds.",
            "zero_severity": "The same clean-subset reference is included at zero severity separately for translation and noise summaries.",
            "paired_difference": "Subtract clean test accuracies for the specified first-minus-second model at each matching training seed; summarize the three differences.",
            "learning_curve_band": "Mean plus/minus one sample standard deviation across the three training seeds at each epoch.",
            "loss": "Mean softmax cross-entropy, dimensionless.",
        },
        "validation_scope": "Consistency of recorded inputs, summaries, histories, parameter archives, and saved checks. This generator does not rerun training, inference, or correctness checks.",
        "clean_summary": clean_summary, "per_run": per_run,
        "robustness_by_seed": robustness_by_seed,
        "robustness_summary": robustness_summary,
        "robustness_evaluations": robustness,
        "paired_comparisons": paired_comparisons,
        "learning_curves": learning_curves,
    }


def latex_assets(report: dict) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    clean = {(r["dataset"], r["model"]): r for r in report["clean_summary"]}
    robust = {
        (r["dataset"], r["model"], r["kind"], r["severity"]): r["accuracy_drop_pp"]
        for r in report["robustness_summary"]
    }
    subset_clean = {
        (dataset, model): stats([
            next(r for r in report["robustness_by_seed"]
                 if (r["dataset"], r["model"], r["seed"]) == (dataset, model, seed))["clean_accuracy_percent"]
            for seed in SEEDS
        ])
        for dataset in DATASETS for model in MODELS
    }
    macros = {
        "FullConfigID": report["config_id"],
        "FullRunCount": "36", "FullEpochRowCount": "540",
        "FullRobustnessEvaluationCount": "432", "FullSeedCount": "3",
        "FullEpochCount": "15", "FullTrainingN": "55{,}000",
        "FullValidationN": "5{,}000", "FullTestN": "10{,}000",
        "FullRobustnessN": "2{,}000", "FullTrainingProbeN": "5{,}000",
    }
    for dataset in DATASETS:
        for model in MODELS:
            prefix = "Full" + MODEL_MACROS[model] + DATASET_MACROS[dataset]
            measured = clean[(dataset, model)]
            for suffix, statistic, digits in (
                ("", measured["test_accuracy_percent"], 2),
                ("TestLoss", measured["test_loss"], 4),
                ("ShiftTwoDrop", robust[(dataset, model, "translation", 2.0)], 2),
                ("NoiseTwentyDrop", robust[(dataset, model, "noise", 0.2)], 2),
                ("RobustClean", subset_clean[(dataset, model)], 2),
            ):
                name = prefix + suffix
                macros[name] = formatted(statistic["mean"], digits)
                macros[name + "SD"] = formatted(statistic["sample_sd"], digits)
                macros[name + "WithSD"] = pm(statistic, digits)

    row_macros, files = {}, {}

    def fragment(filename, macro_name, columns, rows):
        body = "\n".join(" & ".join(row) + r"\\" for row in rows) + "\n"
        files[filename] = (
            "% Generated from the verified FULL run by build_full_assets.py.\n"
            "% Columns: " + columns + "\n" + body
        )
        row_macros[macro_name] = body

    fragment(
        "full_clean_accuracy_rows.tex", "FullCleanAccuracyRows",
        "model; MNIST test accuracy mean +/- sample SD (%); Fashion-MNIST equivalent",
        [[MODELS[model]] + [pm(clean[(dataset, model)]["test_accuracy_percent"])
                          for dataset in DATASETS] for model in MODELS],
    )
    fragment(
        "full_clean_loss_rows.tex", "FullCleanLossRows",
        "model; MNIST test cross-entropy mean +/- sample SD; Fashion-MNIST equivalent",
        [[MODELS[model]] + [pm(clean[(dataset, model)]["test_loss"], 4)
                          for dataset in DATASETS] for model in MODELS],
    )
    fragment(
        "full_robustness_rows.tex", "FullRobustnessRows",
        "dataset; model; two-pixel shift drop mean +/- sample SD (pp); sigma=0.20 noise drop equivalent",
        [[DATASETS[dataset], MODELS[model],
          pm(robust[(dataset, model, "translation", 2.0)]),
          pm(robust[(dataset, model, "noise", 0.2)])]
         for dataset in DATASETS for model in ("mlp", "cnn_max")],
    )
    checkpoint_rows = [
        [DATASETS[r["dataset"]], MODELS[r["model"]], str(r["seed"]), str(r["best_epoch"]),
         formatted(r["training_probe_accuracy_percent"]),
         formatted(r["validation_accuracy_percent"]), formatted(r["test_accuracy_percent"]),
         formatted(r["best_validation_loss"], 4), formatted(r["test_loss"], 4),
         formatted(r["training_seconds_including_jit_and_validation"], 1)]
        for r in report["per_run"]
    ]
    fragment(
        "full_checkpoint_rows.tex", "FullCheckpointRows",
        "dataset; model; seed; selected epoch; training-probe accuracy (%); validation accuracy (%); test accuracy (%); validation CE; test CE; training time including JIT and validation (s)",
        checkpoint_rows,
    )
    for dataset in DATASETS:
        selected = [row[1:] for row in checkpoint_rows if row[0] == DATASETS[dataset]]
        row_macros["Full" + DATASET_MACROS[dataset] + "CheckpointRows"] = (
            "\n".join(" & ".join(row) + r"\\" for row in selected) + "\n"
        )
    all_robust_rows = [
        [DATASETS[dataset], MODELS[model]]
        + [pm(robust[(dataset, model, kind, severity)])
           for kind, severity in (("translation", 1.0), ("translation", 2.0),
                                  ("noise", 0.05), ("noise", 0.1), ("noise", 0.2))]
        for dataset in DATASETS for model in MODELS
    ]
    fragment(
        "full_all_robustness_rows.tex", "FullAllRobustnessRows",
        "dataset; model; shift 1 drop (pp); shift 2 drop (pp); noise 0.05 drop (pp); noise 0.10 drop (pp); noise 0.20 drop (pp); all mean +/- sample SD",
        all_robust_rows,
    )
    for dataset in DATASETS:
        selected = [row[1:] for row in all_robust_rows if row[0] == DATASETS[dataset]]
        row_macros["Full" + DATASET_MACROS[dataset] + "AllRobustnessRows"] = (
            "\n".join(" & ".join(row) + r"\\" for row in selected) + "\n"
        )
    fragment(
        "full_robustness_subset_accuracy_rows.tex", "FullRobustnessSubsetAccuracyRows",
        "model; MNIST clean accuracy on the robustness subset (%); Fashion-MNIST equivalent; both mean +/- sample SD",
        [[MODELS[model]] + [pm(subset_clean[(dataset, model)]) for dataset in DATASETS]
         for model in MODELS],
    )
    fragment(
        "full_robustness_long_rows.tex", "FullRobustnessLongRows",
        "dataset; model; perturbation family; severity; accuracy drop mean +/- sample SD (pp); zero severity repeats the same clean reference for each family",
        [[DATASETS[r["dataset"]], MODELS[r["model"]], r["kind"].capitalize(),
          formatted(r["severity"], 0 if r["kind"] == "translation" else 2),
          pm(r["accuracy_drop_pp"])] for r in report["robustness_summary"]],
    )
    fragment(
        "full_paired_comparison_rows.tex", "FullPairedComparisonRows",
        "dataset; first-minus-second model; paired test-accuracy difference mean +/- sample SD (pp)",
        [[DATASETS[r["dataset"]], MODELS[r["first_model"]] + " minus " + MODELS[r["second_model"]],
          pm(r["accuracy_difference_pp"], signed=True)] for r in report["paired_comparisons"]],
    )
    scalar_text = (
        "% Generated from the verified FULL run by build_full_assets.py.\n"
        "% Accuracy scalars are percentages without percent signs; drops are percentage points.\n"
        "% SD always means sample standard deviation across three training seeds (ddof=1).\n"
        "% Row macros expand directly inside tabular or tabularx.\n"
    )
    for name, value in macros.items():
        scalar_text += "\\newcommand{\\" + name + "}{" + value + "}\n"
    for name, body in row_macros.items():
        scalar_text += "\\newcommand{\\" + name + "}{%\n"
        scalar_text += body.rstrip("\n").replace("\n", "%\n") + "%\n}\n"
    files["full_metrics.tex"] = scalar_text
    return files, macros, row_macros


def make_learning_curves(report: dict, directory: Path, evidence: Evidence) -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 8.5, "axes.titlesize": 9.5,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.65))
    try:
        for ax, dataset in zip(axes, DATASETS):
            for model, color in (("mlp", "#595959"), ("cnn_max", "#156082")):
                values = report["learning_curves"][dataset][model]
                epochs = np.asarray(values["epoch"])
                for metric, label, linestyle in (
                    ("val_loss", "validation", "-"),
                    ("train_probe_loss", "training probe", "--"),
                ):
                    mean = np.asarray(values[metric]["mean"])
                    spread = np.asarray(values[metric]["sample_sd"])
                    ax.fill_between(
                        epochs, mean - spread, mean + spread,
                        color=color, alpha=0.13, linewidth=0,
                    )
                    ax.plot(
                        epochs, mean, color=color, linestyle=linestyle,
                        linewidth=1.35, label=MODELS[model] + " " + label,
                    )
            ax.set(title=DATASETS[dataset], xlabel="Epoch", ylabel="Cross-entropy")
            ax.set_xticks([1, 5, 10, 15])
            ax.set_xlim(1, 15)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#BBBBBB", alpha=0.3, linewidth=0.5)
        handles = [
            matplotlib.lines.Line2D([], [], color="#595959", linewidth=1.35),
            matplotlib.lines.Line2D([], [], color="#156082", linewidth=1.35),
            matplotlib.lines.Line2D([], [], color="black", linewidth=1.35, linestyle="--"),
            matplotlib.lines.Line2D([], [], color="black", linewidth=1.35, linestyle="-"),
        ]
        labels = ["MLP", "CNN max", "Training probe", "Validation"]
        legend = fig.legend(
            handles, labels, loc="lower center", ncol=4, frameon=False,
            fontsize=7.6, bbox_to_anchor=(0.5, 0.005),
            handlelength=2.4, columnspacing=1.8,
        )
        fig.subplots_adjust(left=0.09, right=0.985, bottom=0.41, top=0.86, wspace=0.42)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        legend_box = legend.get_window_extent(renderer)
        evidence.check(
            "learning-curve x labels do not overlap the legend",
            all(not ax.xaxis.label.get_window_extent(renderer).overlaps(legend_box) for ax in axes),
        )
        bounds = fig.bbox
        evidence.check(
            "learning-curve labels fit inside the figure",
            all(
                bounds.x0 - 1 <= box.x0 and box.x1 <= bounds.x1 + 1
                and bounds.y0 - 1 <= box.y0 and box.y1 <= bounds.y1 + 1
                for box in [legend_box] + [ax.get_tightbbox(renderer) for ax in axes]
            ),
        )
        fig.savefig(
            directory / "full_learning_curves.pdf",
            metadata={
                "Title": "FULL experiment: training-probe and validation cross-entropy",
                "Subject": report["run_identity"] + "; three seeds; shaded sample SD",
                "Creator": "build_full_assets.py", "CreationDate": None,
            },
        )
        fig.savefig(directory / "full_learning_curves.png", dpi=300)
    finally:
        plt.close(fig)


def make_all_model_learning_curves(
    report: dict, directory: Path, evidence: Evidence
) -> None:
    """Plot all six architectures at the appendix's final physical page width."""
    styles = {
        "mlp": ("#595959", "-"),
        "cnn_max": ("#156082", "-"),
        "cnn_avg": ("#D55E00", "--"),
        "cnn_subsample": ("#009E73", "-."),
        "cnn_max_gap": ("#7A68A6", "--"),
        "cnn_no_pool_gap": ("#A6761D", ":"),
    }
    panels = (
        ("train_probe_loss", "Training probe loss", "Cross-entropy", 1.0),
        ("val_loss", "Validation loss", "Cross-entropy", 1.0),
        ("train_probe_accuracy", "Training probe accuracy", "Accuracy (%)", 100.0),
        ("val_accuracy", "Validation accuracy", "Accuracy (%)", 100.0),
    )
    with plt.rc_context({
        "font.family": "DejaVu Sans", "font.size": 8.5,
        "axes.labelsize": 8.5, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    }):
        for dataset in DATASETS:
            fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.5))
            try:
                for ax, (metric, title, ylabel, scale) in zip(axes.ravel(), panels):
                    for model in MODELS:
                        values = report["learning_curves"][dataset][model]
                        epochs = np.asarray(values["epoch"])
                        mean = scale * np.asarray(values[metric]["mean"])
                        spread = scale * np.asarray(values[metric]["sample_sd"])
                        color, linestyle = styles[model]
                        ax.fill_between(
                            epochs, mean - spread, mean + spread,
                            color=color, alpha=0.12, linewidth=0,
                        )
                        ax.plot(
                            epochs, mean, color=color, linestyle=linestyle,
                            linewidth=1.3, label=MODELS[model],
                        )
                    ax.set(title=title, xlabel="Epoch", ylabel=ylabel)
                    ax.set_xticks([1, 5, 10, 15])
                    ax.set_xlim(1, 15)
                    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=4))
                    if scale == 100.0:
                        lower, upper = ax.get_ylim()
                        ax.set_ylim(max(0.0, lower), min(100.0, upper))
                    else:
                        ax.set_ylim(bottom=0)
                    ax.grid(axis="y", color="#BBBBBB", alpha=0.3, linewidth=0.5)
                for ax in axes[0, :]:
                    ax.set_xlabel("")
                title_artist = fig.suptitle(DATASETS[dataset], fontsize=10, y=0.985)
                handles, labels = axes[0, 0].get_legend_handles_labels()
                legend = fig.legend(
                    handles, labels, loc="lower center", ncol=3, frameon=False,
                    fontsize=8, bbox_to_anchor=(0.5, 0.007),
                    handlelength=2.4, columnspacing=1.8, labelspacing=0.6,
                )
                fig.subplots_adjust(
                    left=0.10, right=0.985, bottom=0.25, top=0.86,
                    wspace=0.42, hspace=0.65,
                )
                fig.canvas.draw()
                renderer = fig.canvas.get_renderer()
                legend_box = legend.get_window_extent(renderer)
                evidence.check(
                    dataset + ": appendix x labels do not overlap the legend",
                    all(
                        not ax.xaxis.label.get_window_extent(renderer).overlaps(legend_box)
                        for ax in axes[1, :]
                    ),
                )
                axis_boxes = [ax.get_tightbbox(renderer) for ax in axes.ravel()]
                evidence.check(
                    dataset + ": appendix panel labels do not overlap",
                    all(
                        not first.overlaps(second)
                        for i, first in enumerate(axis_boxes)
                        for second in axis_boxes[i + 1:]
                    ),
                )
                bounds = fig.bbox
                evidence.check(
                    dataset + ": appendix labels fit inside the figure",
                    all(
                        bounds.x0 - 1 <= box.x0 and box.x1 <= bounds.x1 + 1
                        and bounds.y0 - 1 <= box.y0 and box.y1 <= bounds.y1 + 1
                        for box in axis_boxes + [
                            legend_box, title_artist.get_window_extent(renderer)
                        ]
                    ),
                )
                stem = "full_" + dataset + "_all_curves"
                fig.savefig(
                    directory / (stem + ".pdf"),
                    metadata={
                        "Title": DATASETS[dataset] + ": all six FULL learning curves",
                        "Subject": report["run_identity"] + "; three seeds; shaded sample SD",
                        "Creator": "build_full_assets.py", "CreationDate": None,
                    },
                )
                fig.savefig(directory / (stem + ".png"), dpi=300)
            finally:
                plt.close(fig)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="Completed FULL evidence directory.")
    parser.add_argument("--output-dir", type=Path, default=ROOT, help="Report root containing generated/ and figures/.")
    args = parser.parse_args(argv)
    run_dir = args.run_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    evidence = Evidence(run_dir)
    try:
        report = collect_evidence(evidence)
        files, macros, row_macros = latex_assets(report)
        report["source_directory"] = os.path.relpath(run_dir, output_dir)
        report["latex_scalar_macros"] = macros
        report["latex_row_macro_names"] = list(row_macros)
        report["recommended_learning_curve_caption"] = (
            "Mean training-probe (dashed) and validation (solid) cross-entropy over "
            "three training seeds. Shading shows plus/minus one sample standard "
            "deviation at each epoch. The fixed training probe and validation set "
            "each contain 5,000 examples."
        )
        report["recommended_all_model_curve_caption"] = (
            "Learning curves for all six models. The top row shows training-probe "
            "and validation cross-entropy; the bottom row shows the corresponding "
            "accuracies. Lines are means across three training seeds and shading "
            "shows plus/minus one sample standard deviation. Both monitored sets "
            "contain 5,000 examples. Accuracy is displayed as a percentage."
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".full-assets-", dir=output_dir) as temporary:
            stage = Path(temporary)
            generated = stage / "generated"
            figures = stage / "figures"
            generated.mkdir()
            figures.mkdir()
            make_learning_curves(report, figures, evidence)
            make_all_model_learning_curves(report, figures, evidence)
            report["validation_checks"] = evidence.checks
            report["input_sha256"] = evidence.hashes
            for filename, content in files.items():
                (generated / filename).write_text(content, encoding="utf-8")
            (generated / "full_metrics.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            for directory in (generated, figures):
                target = output_dir / directory.name
                target.mkdir(exist_ok=True)
                for path in sorted(directory.iterdir()):
                    os.replace(path, target / path.name)
        print(json.dumps({
            "status": "complete", "run_identity": report["run_identity"],
            "counts": report["counts"], "checks_passed": len(evidence.checks),
            "outputs": [
                str(output_dir / "generated" / filename) for filename in sorted(files)
            ] + [
                str(output_dir / "generated/full_metrics.json"),
                str(output_dir / "figures/full_learning_curves.pdf"),
                str(output_dir / "figures/full_learning_curves.png"),
                str(output_dir / "figures/full_mnist_all_curves.pdf"),
                str(output_dir / "figures/full_mnist_all_curves.png"),
                str(output_dir / "figures/full_fashion_mnist_all_curves.pdf"),
                str(output_dir / "figures/full_fashion_mnist_all_curves.png"),
            ],
        }, indent=2))
        return 0
    except (EvidenceError, KeyError, TypeError, ValueError, OSError) as error:
        print(
            "FULL assets were not generated. Complete the experiment and resolve "
            "the following evidence check before running this script again:\n"
            + str(error), file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
