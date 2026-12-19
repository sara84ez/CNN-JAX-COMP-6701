#!/usr/bin/env python3
"""Evaluate completed FULL checkpoints on official test IDs outside the pilot.

This program never trains, downloads data, or executes notebook top-level code.
It reuses an allow-list of original source definitions and the original nested
evaluation step. --check-only does not import JAX or run model inference.
"""
from __future__ import annotations

import argparse
import ast
import copy
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("mlp", "cnn_max", "cnn_avg", "cnn_subsample", "cnn_max_gap", "cnn_no_pool_gap")
DATASETS = ("mnist", "fashion_mnist")
SEEDS = (0, 1, 2)
EXPECTED_CONFIG_ID = "37ddbf694e"
TEST_FILES = ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
DEFINITIONS = {
    7: ("read_idx",),
    10: ("relu", "dense", "conv2d", "pool2d", "parameter_count", "forward"),
    12: ("log_softmax", "batch_statistics"),
    16: ("batches", "evaluate", "write_csv", "load_parameters"),
    22: ("mean_std",),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def parse_source(path):
    """Extract original definitions; reject unexpected/missing code structure."""
    source = Path(path).read_text(encoding="utf-8")
    pieces = re.split(r"^# Notebook cell (\d+)\n", source, flags=re.M)
    cells = {int(pieces[i]): pieces[i + 1] for i in range(1, len(pieces), 2)}
    trees = {number: ast.parse(text) for number, text in cells.items()}
    nodes, identities = [], []
    for number, names in DEFINITIONS.items():
        functions = {node.name: node for node in trees[number].body if isinstance(node, ast.FunctionDef)}
        for name in names:
            require(name in functions, f"Missing original definition: cell {number}, {name}")
            node = functions[name]
            require(not node.decorator_list, f"Unexpected decorator on {name}")
            nodes.append(copy.deepcopy(node))
            segment = ast.get_source_segment(cells[number], node)
            identities.append({"cell_1_based": number, "definition": name,
                               "source_sha256": hashlib.sha256(segment.encode()).hexdigest()})

    def literal_assignment(number, name):
        matches = [node for node in trees[number].body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)]
        require(len(matches) == 1, f"Expected one {name} assignment in cell {number}")
        return matches[0], ast.literal_eval(matches[0].value)

    spec_node, specifications = literal_assignment(10, "CNN_SPECS")
    nodes.insert(0, copy.deepcopy(spec_node))
    _, comparisons = literal_assignment(30, "COMPARISONS")
    require(set(specifications) == set(MODELS) - {"mlp"}, "Unexpected CNN specifications")

    # Preserve the exact original evaluation_step body and closure argument.
    # The factory deliberately excludes the original train_step definition.
    make_ops = next(node for node in trees[12].body
                    if isinstance(node, ast.FunctionDef) and node.name == "make_operations")
    evaluation = next(node for node in make_ops.body
                      if isinstance(node, ast.FunctionDef) and node.name == "evaluation_step")
    require(not evaluation.decorator_list, "Unexpected evaluation-step decorator")
    factory = ast.parse("def _make_confirmation_step(model_name):\n    pass\n").body[0]
    factory.args = copy.deepcopy(make_ops.args)
    factory.body = [copy.deepcopy(evaluation),
                    ast.parse("return jax.jit(evaluation_step)").body[0]]
    nodes.append(factory)
    identities.append({"cell_1_based": 12, "definition": "make_operations.evaluation_step",
                       "source_sha256": hashlib.sha256(ast.get_source_segment(cells[12], evaluation).encode()).hexdigest()})
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    compiled = compile(module, str(path) + ":confirmation-definitions", "exec")
    return compiled, identities, comparisons


def index_plan(run_dir, pilot_dir, dataset):
    full_path = run_dir / f"{dataset}_split_indices.npz"
    pilot_path = pilot_dir / f"{dataset}_split_indices.npz"
    with np.load(full_path, allow_pickle=False) as archive:
        full_ids = archive["test"].copy()
    with np.load(pilot_path, allow_pickle=False) as archive:
        pilot_ids = archive["test"].copy()
    require(np.issubdtype(full_ids.dtype, np.integer) and np.issubdtype(pilot_ids.dtype, np.integer),
            f"{dataset}: test IDs must be integers")
    require(full_ids.shape == (10000,) and np.array_equal(np.sort(full_ids), np.arange(10000)),
            f"{dataset}: FULL test IDs must be a permutation of the official 10000 IDs")
    require(pilot_ids.shape == (500,) and np.unique(pilot_ids).size == 500
            and pilot_ids.min() >= 0 and pilot_ids.max() < 10000,
            f"{dataset}: pilot must contain 500 distinct official test IDs")
    positions = np.flatnonzero(~np.isin(full_ids, pilot_ids))
    official_ids = full_ids[positions]
    require(official_ids.shape == (9500,) and np.unique(official_ids).size == 9500,
            f"{dataset}: confirmation set must contain 9500 distinct images")
    require(np.intersect1d(official_ids, pilot_ids).size == 0,
            f"{dataset}: confirmation/pilot overlap")
    require(np.array_equal(np.sort(np.concatenate([official_ids, pilot_ids])), np.arange(10000)),
            f"{dataset}: confirmation and pilot must partition the official test set")
    return {
        "official_ids": official_ids, "full_positions": positions, "excluded_ids": pilot_ids,
        "metadata": {"full_indices_file": str(full_path), "full_indices_sha256": sha256(full_path),
                     "pilot_indices_file": str(pilot_path), "pilot_indices_sha256": sha256(pilot_path),
                     "official_test_n": 10000, "excluded_pilot_n": 500, "confirmation_n": 9500,
                     "overlap_n": 0, "order": "FULL test order, after filtering by official test ID"},
    }


def cache_identity(run_dir, pilot_dir, data_root, dataset):
    full_manifest_path = run_dir / f"{dataset}_data_manifest.json"
    pilot_manifest_path = pilot_dir / f"{dataset}_data_manifest.json"
    full_manifest = {r["filename"]: r["sha256"] for r in read_json(full_manifest_path)}
    pilot_manifest = {r["filename"]: r["sha256"] for r in read_json(pilot_manifest_path)}
    records = []
    for filename in TEST_FILES:
        path = data_root / dataset / filename
        require(path.is_file(), f"Missing cached IDX file: {path}; this evaluator never downloads")
        actual = sha256(path)
        require(actual == full_manifest.get(filename) == pilot_manifest.get(filename),
                f"{dataset}/{filename}: cached test data must match FULL and pilot manifests")
        records.append({"filename": filename, "path": str(path), "sha256": actual})
    return records


def completed_runs(run_dir, config):
    complete, pending = [], []
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                directory = run_dir / dataset / f"{model}_seed{seed}"
                paths = {"summary": directory / "summary.json", "history": directory / "history.csv",
                         "checkpoint": directory / "best_params.npz"}
                if not all(p.is_file() for p in paths.values()):
                    pending.append(f"{dataset}/{model}/seed{seed}")
                    continue
                try:
                    summary, history = read_json(paths["summary"]), read_csv(paths["history"])
                except (json.JSONDecodeError, OSError):
                    pending.append(f"{dataset}/{model}/seed{seed}: record not yet readable")
                    continue
                require((summary["dataset"], summary["model"], summary["seed"]) == (dataset, model, seed),
                        f"Run identity mismatch in {directory}")
                require([int(row["epoch"]) for row in history] == list(range(1, config["epochs"] + 1)),
                        f"Incomplete/inconsistent history in {directory}")
                best = min(history, key=lambda row: float(row["val_loss"]))
                require(summary["best_epoch"] == int(best["epoch"])
                        and math.isclose(summary["best_val_loss"], float(best["val_loss"]), rel_tol=1e-12, abs_tol=1e-12),
                        f"Checkpoint selection mismatch in {directory}")
                require(summary["test_n"] == 10000, f"Unexpected primary test count in {directory}")
                complete.append({"dataset": dataset, "model": model, "seed": seed, "summary": summary,
                                 "checkpoint": paths["checkpoint"],
                                 "checkpoint_sha256": sha256(paths["checkpoint"]),
                                 "summary_sha256": sha256(paths["summary"]),
                                 "history_sha256": sha256(paths["history"])})
    return complete, pending


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, help="Completed FULL run directory; default: execution/active_run.json")
    parser.add_argument("--source-script", type=Path, default=ROOT / "execution/CNN_JAX_Full.py")
    parser.add_argument("--data-root", type=Path, default=ROOT / "cnn_data")
    parser.add_argument("--pilot-evidence-dir", type=Path,
                        default=ROOT.parent / "6701_links_update/COMP6701_Final_Report_Source/evidence/kaggle_run")
    parser.add_argument("--protocol-file", type=Path, default=ROOT / "execution/full_protocol.json")
    parser.add_argument("--executed-notebook", type=Path, default=ROOT / "execution/CNN_JAX_Full_Executed.ipynb")
    parser.add_argument("--check-only", action="store_true", help="Check source, cache and ID plan; no JAX import/inference/writes")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing confirmation outputs with a fresh evaluation")
    return parser.parse_args()


def main():
    args = parse_args()
    run_dir = (args.run_dir or Path(read_json(ROOT / "execution/active_run.json")["output"])).resolve()
    pilot_dir, data_root = args.pilot_evidence_dir.resolve(), args.data_root.resolve()
    config_path, source_path = run_dir / "config.json", args.source_script.resolve()
    config = read_json(config_path)
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    require(config_id == EXPECTED_CONFIG_ID and config["mode"] == "full", "Unexpected FULL configuration identity")
    require(tuple(config["models"]) == MODELS and tuple(config["datasets"]) == DATASETS
            and tuple(config["seeds"]) == SEEDS and config["epochs"] == 15, "Unexpected experiment grid")
    source_hash = sha256(source_path)
    original_protocol = read_json(args.protocol_file)
    require(original_protocol["source_sha256"] == source_hash, "Source differs from the pre-execution protocol")
    require(original_protocol.get("no_test_based_tuning") is True
            and "excluding the 500 pilot test indices" in original_protocol.get("additional_confirmation", ""),
            "The pre-execution protocol does not identify this confirmation evaluation")
    pilot_config = read_json(pilot_dir / "config.json")
    require(pilot_config["mode"] == "quick" and pilot_config["test_n"] == 500,
            "Unexpected pilot evidence configuration")
    compiled, imported_definitions, comparisons = parse_source(source_path)
    plans = {d: index_plan(run_dir, pilot_dir, d) for d in DATASETS}
    cached = {d: cache_identity(run_dir, pilot_dir, data_root, d) for d in DATASETS}
    complete, pending = completed_runs(run_dir, config)
    try:
        notebook = read_json(args.executed_notebook)
        execution_record = notebook.get("metadata", {}).get("execution_provenance", {})
    except (OSError, json.JSONDecodeError):
        execution_record = {"status": "not available or currently being written"}
    readiness = {"config_id": config_id, "source_sha256": source_hash,
                 "complete_training_runs": len(complete), "pending_training_runs": len(pending),
                 "notebook_execution_status": execution_record.get("status"),
                 "confirmation_indices": {d: plans[d]["metadata"] for d in DATASETS},
                 "original_definitions_selected": imported_definitions,
                 "jax_imported": False, "model_inference_performed": False}
    if args.check_only:
        print(json.dumps(readiness, indent=2))
        return 0
    require(not pending and len(complete) == 36, f"FULL training is incomplete ({len(complete)}/36). Use --check-only during training.")
    require(execution_record.get("status") == "completed" and execution_record.get("source_sha256") == source_hash,
            "Wait until the complete notebook run finishes before confirmation evaluation")
    saved_environment = read_json(run_dir / "environment.json")
    require(saved_environment["config_id"] == config_id, "Saved execution environment/configuration mismatch")

    output_names = ["confirmation_per_seed.csv", "confirmation_summary.csv", "confirmation_paired_per_seed.csv",
                    "confirmation_paired_summary.csv", "confirmation_protocol.json", "confirmation_evaluation.log"]
    existing = [name for name in output_names if (run_dir / name).exists()]
    require(args.overwrite or not existing, "Confirmation outputs already exist; inspect them before using --overwrite: " + ", ".join(existing))

    # Delayed imports: --check-only and incomplete-run exits cannot initialize JAX.
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    from jax import lax
    from importlib import metadata
    versions = {name: metadata.version(name) for name in ("numpy", "jax", "jaxlib")}
    for name in ("jax", "jaxlib"):
        require(versions[name] == saved_environment["versions"][name],
                f"Use the training runtime: {name} {versions[name]} != recorded {saved_environment['versions'][name]}")
    require(jax.default_backend() == saved_environment["backend"], "Confirmation backend differs from the FULL training backend")
    namespace = {"np": np, "jax": jax, "jnp": jnp, "lax": lax,
                 "Path": Path, "gzip": gzip, "struct": struct, "csv": csv, "os": os, "CFG": config}
    exec(compiled, namespace)
    namespace["OPERATIONS"] = {name: (None, namespace["_make_confirmation_step"](name)) for name in MODELS}
    require("train_model" not in namespace and "get_idx_file" not in namespace and "adam_update" not in namespace,
            "Unexpected training/download definitions in the evaluation namespace")

    protocol = {
        "status": "running", "started_utc": utc_now(), "full_run_id": run_dir.name,
        "configuration_id": config_id, "configuration_sha256": sha256(config_path),
        "source_script": str(source_path), "source_sha256": source_hash,
        "evaluator_sha256": sha256(Path(__file__)), "pre_execution_protocol_sha256": sha256(args.protocol_file),
        "pre_execution_protocol": original_protocol,
        "executed_notebook": str(args.executed_notebook), "executed_notebook_sha256": sha256(args.executed_notebook),
        "pilot_evidence_directory": str(pilot_dir), "pilot_configuration_sha256": sha256(pilot_dir / "config.json"),
        "protocol": "Evaluate each already validation-selected FULL checkpoint on the 9500 official test IDs outside the original pilot's 500 IDs. Preserve FULL test order. No retraining, checkpoint selection or tuning uses these scores.",
        "metric_definitions": {"accuracy": "correct predictions / 9500, stored as a fraction",
                               "loss": "mean masked multiclass cross-entropy via the original evaluation functions",
                               "summary_std": "sample standard deviation across training seeds 0,1,2 (ddof=1), not a confidence interval",
                               "paired_difference": "100 * (first-model accuracy - second-model accuracy) within the same dataset and seed"},
        "training_performed": False, "downloads_performed": False,
        "runtime": {"python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
                    "versions": versions, "backend": jax.default_backend(), "devices": [str(d) for d in jax.devices()]},
        "imported_definitions": imported_definitions,
        "datasets": {d: {**plans[d]["metadata"], "cached_test_files": cached[d]} for d in DATASETS},
        "checkpoint_identities": [{k: v for k,v in row.items() if k != "summary"} for row in complete],
        "completed_evaluations": 0,
    }
    for row in protocol["checkpoint_identities"]:
        row["checkpoint"] = str(row["checkpoint"])
    protocol_path = run_dir / "confirmation_protocol.json"
    write_json(protocol_path, protocol)
    started = time.perf_counter()
    log_path = run_dir / "confirmation_evaluation.log"
    with log_path.open("w", encoding="utf-8", buffering=1) as log:
        def emit(message):
            line = f"[{utc_now()}] {message}"
            print(line, flush=True)
            log.write(line + "\n")
        try:
            emit(f"Run={run_dir.name}; config={config_id}; source_sha256={source_hash}")
            emit(f"Backend={jax.default_backend()}; versions={versions}; fixed confirmation protocol; no training")
            result_rows = []
            for dataset in DATASETS:
                plan = plans[dataset]
                raw_x = namespace["read_idx"](data_root / dataset / TEST_FILES[0])
                raw_y = namespace["read_idx"](data_root / dataset / TEST_FILES[1])
                require(raw_x.shape == (10000, 28, 28) and raw_y.shape == (10000,), f"{dataset}: invalid official test shapes")
                require(set(np.unique(raw_y)) == set(range(10)), f"{dataset}: invalid test labels")
                ids = plan["official_ids"]
                x = raw_x[ids].astype(np.float32)[..., None] / np.float32(255.0)
                y = raw_y[ids].astype(np.int32)
                del raw_x, raw_y
                index_path = run_dir / f"{dataset}_confirmation_indices.npz"
                np.savez_compressed(index_path, official_test_ids=ids, full_test_positions=plan["full_positions"],
                                    excluded_pilot_official_test_ids=plan["excluded_ids"])
                protocol["datasets"][dataset].update({"confirmation_indices_file": index_path.name,
                                                      "confirmation_indices_sha256": sha256(index_path),
                                                      "class_counts": {str(label): int((y == label).sum()) for label in range(10)}})
                emit(f"{dataset}: confirmation_n={len(y)}; excluded_pilot_n=500; overlap_n=0; indices_sha256={sha256(index_path)}")
                for run in [r for r in complete if r["dataset"] == dataset]:
                    require(sha256(run["checkpoint"]) == run["checkpoint_sha256"], "Checkpoint changed after preflight")
                    params = namespace["load_parameters"](run["checkpoint"])
                    require(namespace["parameter_count"](params) == run["summary"]["parameters"], "Checkpoint parameter count mismatch")
                    require(all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree_util.tree_leaves(params)), "Checkpoint contains nonfinite values")
                    metrics = namespace["evaluate"](params, x, y, run["model"])
                    require(metrics["n"] == 9500 and math.isfinite(metrics["loss"]) and 0 <= metrics["accuracy"] <= 1,
                            "Invalid confirmation metrics")
                    correct = int(round(metrics["accuracy"] * metrics["n"]))
                    require(math.isclose(correct / 9500, metrics["accuracy"], abs_tol=1e-12), "Non-integral correct-prediction count")
                    row = {"dataset": dataset, "model": run["model"], "seed": run["seed"],
                           "parameters": run["summary"]["parameters"], "best_epoch": run["summary"]["best_epoch"],
                           "confirmation_n": metrics["n"], "excluded_pilot_n": 500, "confirmation_correct": correct,
                           "confirmation_accuracy": metrics["accuracy"], "confirmation_loss": metrics["loss"],
                           "checkpoint_sha256": run["checkpoint_sha256"]}
                    result_rows.append(row)
                    namespace["write_csv"](run_dir / "confirmation_per_seed.csv", result_rows)
                    protocol["completed_evaluations"] = len(result_rows)
                    write_json(protocol_path, protocol)
                    emit(f"{dataset}/{run['model']}/seed{run['seed']}: n=9500 accuracy={metrics['accuracy']:.8f} loss={metrics['loss']:.8f} best_epoch={row['best_epoch']} checkpoint_sha256={row['checkpoint_sha256']}")
                del x, y

            require(len(result_rows) == 36, "Expected all 36 confirmation evaluations")
            lookup = {(r["dataset"],r["model"],r["seed"]):r for r in result_rows}
            summary_rows, paired_rows, paired_summary = [], [], []
            for dataset in DATASETS:
                for model in MODELS:
                    rows = [lookup[(dataset,model,seed)] for seed in SEEDS]
                    acc_mean, acc_std = namespace["mean_std"]([r["confirmation_accuracy"] for r in rows])
                    loss_mean, loss_std = namespace["mean_std"]([r["confirmation_loss"] for r in rows])
                    summary_rows.append({"dataset":dataset, "model":model, "parameters":rows[0]["parameters"],
                                         "seeds":3, "confirmation_n":9500, "confirmation_accuracy_mean":acc_mean,
                                         "confirmation_accuracy_std":acc_std, "confirmation_loss_mean":loss_mean,
                                         "confirmation_loss_std":loss_std})
                for first, second in comparisons:
                    differences = []
                    for seed in SEEDS:
                        difference = 100 * (lookup[(dataset,first,seed)]["confirmation_accuracy"] - lookup[(dataset,second,seed)]["confirmation_accuracy"])
                        differences.append(difference)
                        paired_rows.append({"dataset":dataset, "first_model":first, "second_model":second,
                                            "seed":seed, "confirmation_n":9500, "accuracy_difference_pp":difference})
                    mean, spread = namespace["mean_std"](differences)
                    paired_summary.append({"dataset":dataset, "first_model":first, "second_model":second,
                                           "seeds":3, "confirmation_n":9500, "accuracy_difference_pp_mean":mean,
                                           "accuracy_difference_pp_std":spread})
            namespace["write_csv"](run_dir / "confirmation_summary.csv", summary_rows)
            namespace["write_csv"](run_dir / "confirmation_paired_per_seed.csv", paired_rows)
            namespace["write_csv"](run_dir / "confirmation_paired_summary.csv", paired_summary)
            require(sha256(source_path) == source_hash, "Original source changed during evaluation")
            for run in complete:
                require(sha256(run["checkpoint"]) == run["checkpoint_sha256"], "Checkpoint changed during evaluation")
            protocol.update(status="completed", completed_utc=utc_now(), elapsed_seconds=time.perf_counter()-started,
                            summary_rows=len(summary_rows), paired_rows=len(paired_rows), paired_summary_rows=len(paired_summary),
                            output_sha256={name:sha256(run_dir/name) for name in output_names[:4]})
            write_json(protocol_path, protocol)
            emit("Completed 36 checkpoint evaluations, 12 model summaries, 24 paired-seed differences and 8 paired summaries.")
        except BaseException as error:
            protocol.update(status="failed", failed_utc=utc_now(), error=f"{type(error).__name__}: {error}",
                            elapsed_seconds=time.perf_counter()-started)
            write_json(protocol_path, protocol)
            emit(protocol["error"])
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
