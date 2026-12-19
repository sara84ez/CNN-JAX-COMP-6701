#!/usr/bin/env python3
"""Read-only, independent verification of the completed COMP6701 FULL package.

Only saved JSON, CSV, NPZ, Python, LaTeX and notebook files are read. No project
module is imported, no JAX inference/training occurs, and no files are written.
The JSON audit is printed to stdout; exit status is 0 only if all scopes pass.
NumPy is needed solely to inspect saved arrays. PDF text checks are optional
and require PyMuPDF when --pdf is supplied.

Example, from the working project or a packaged source directory:
  python review/verify_final_package.py --report-dir report_source
  python review/verify_final_package.py --report-dir . --run-dir evidence/full_run \
    --pilot-dir evidence/pilot_run --notebook execution/CNN_JAX_Full_Executed.ipynb \
    --source-script execution/CNN_JAX_Full.py \
    --original-notebook execution/CNN_JAX_Kaggle_v360938570.ipynb
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("mnist", "fashion_mnist")
MODELS = ("mlp", "cnn_max", "cnn_avg", "cnn_subsample", "cnn_max_gap", "cnn_no_pool_gap")
SEEDS = (0, 1, 2)
GRID = {(d, m, s) for d in DATASETS for m in MODELS for s in SEEDS}
PAIRS = (("cnn_max", "mlp"), ("cnn_max", "cnn_avg"),
         ("cnn_max", "cnn_subsample"), ("cnn_max_gap", "cnn_no_pool_gap"))
PARAMETERS = {"mlp": 44530, "cnn_max": 44426, "cnn_avg": 44426,
              "cnn_subsample": 44426, "cnn_max_gap": 15626, "cnn_no_pool_gap": 15626}
CONFIG_ID = "37ddbf694e"
CORRECTNESS = [
    "Convolution matches independent NumPy reference",
    "Max/average pooling and subsampling match hand calculations",
    "Stable cross-entropy and padding mask",
    "Convolution gradient matches finite differences",
    "Adam first update matches the bias-corrected formula",
    "Shared convolution is translation-equivariant away from boundaries",
    "All model shapes/gradients are valid; parameter budgets are matched",
]
AUTHORS = {"Laxmipathiraj Venkatasalapathi": "40325509", "Khadijeh Ezzati": "40295160",
           "Jaskaran Singh": "40351380"}
LINKS = {
    "github_repository": "https://github.com/sara84ez/CNN-JAX-COMP-6701",
    "github_notebook": "https://github.com/sara84ez/CNN-JAX-COMP-6701/blob/main/cnn-jax.ipynb",
    "github_verified_commit": "e3d9e3642a677ce1fdbe2ba7e72b7e0d5d0adad0",
    "github_notebook_blob_sha": "4ebebc44977ae8c8f8c0af4dbc5e0b6523cfe729",
    "kaggle_development_notebook": "https://www.kaggle.com/code/saraezati/cnn-jax?scriptVersionId=380101859",
    "kaggle_pilot_execution": "https://www.kaggle.com/code/saraezati/cnn-jax?scriptVersionId=360938570",
}
ORIGINAL_NOTEBOOK_SHA256 = "e58e2fb3f0b7840e9fff6ed3cd02ce67d8a1f25e51b5e926042c26e3c0717951"
ORIGINAL_SCRIPT_SHA256 = "f95627edc7bfaf853120e2e1e1874f6a4b650dc0ae295b8db5dc9b5de28b93c7"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key].copy() for key in data.files}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def near(a, b):
    return math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(
        float(a), float(b), rel_tol=1e-9, abs_tol=1e-10)


def key(row):
    return row["dataset"], row["model"], int(row["seed"])


def text(cell):
    return cell["source"] if isinstance(cell["source"], str) else "".join(cell["source"])


def script_cells(path):
    pieces = re.split(r"^# Notebook cell (\d+)\n", Path(path).read_text(), flags=re.M)
    return {int(pieces[i]): pieces[i + 1].rstrip() for i in range(1, len(pieces), 2)}


class Audit:
    def __init__(self):
        self.records, self.scopes, self.facts = [], [], {}

    def check(self, name, condition, detail=None):
        row = {"check": name, "passed": bool(condition)}
        if detail is not None:
            row["detail"] = detail
        self.records.append(row)
        if not condition:
            raise ValueError(name + (": " + str(detail) if detail is not None else ""))

    def scope(self, name, function):
        start = len(self.records)
        try:
            function()
            self.scopes.append({"scope": name, "status": "passed", "checks": len(self.records) - start})
        except Exception as error:
            self.scopes.append({"scope": name, "status": "failed", "error": f"{type(error).__name__}: {error}",
                                "checks": len(self.records) - start})

    def stats(self, name, values, saved):
        values = list(map(float, values))
        self.check(name + ": three-seed mean/sample SD", len(values) == 3
                   and near(saved["mean"], statistics.fmean(values))
                   and near(saved["sample_sd"], statistics.stdev(values))
                   and saved["n_seeds"] == 3
                   and set(saved["per_seed"]) == {"0", "1", "2"}
                   and all(near(saved["per_seed"][str(s)], v) for s, v in zip(SEEDS, values)))


def verify_training(a, paths, state):
    run = paths["run"]
    cfg = load_json(run / "config.json")
    cfg_id = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:10]
    a.check("exact FULL configuration hash", cfg_id == CONFIG_ID)
    a.check("six models, two datasets, three seeds, 15 epochs", cfg["models"] == list(MODELS)
            and cfg["datasets"] == list(DATASETS) and cfg["seeds"] == list(SEEDS) and cfg["epochs"] == 15)
    rows = load_csv(run / "results_per_seed.csv")
    lookup = {key(r): r for r in rows}
    a.check("36 unique primary-result rows", len(rows) == 36 and set(lookup) == GRID, {"found": len(rows)})
    histories, checkpoints = {}, {}
    for d, m, s in sorted(GRID):
        label = f"{d}/{m}_seed{s}"
        directory = run / label
        row = lookup[(d, m, s)]
        summary = load_json(directory / "summary.json")
        a.check(label + ": summary equals results row", all(
            summary[f] == value if f in ("dataset", "model") else near(summary[f], value)
            for f, value in row.items()))
        history = load_csv(directory / "history.csv")
        a.check(label + ": 15 ordered epoch rows", [int(r["epoch"]) for r in history] == list(range(1, 16)))
        best = min(history, key=lambda r: float(r["val_loss"]))
        a.check(label + ": first minimum validation-loss checkpoint", int(row["best_epoch"]) == int(best["epoch"])
                and near(row["best_val_loss"], best["val_loss"]))
        a.check(label + ": clean sample count and metric range", int(row["test_n"]) == 10000
                and 0 <= float(row["test_accuracy"]) <= 1 and float(row["test_loss"]) >= 0
                and near(float(row["test_accuracy"]) * 10000, round(float(row["test_accuracy"]) * 10000)))
        archive = load_npz(directory / "best_params.npz")
        a.check(label + ": finite selected checkpoint and parameter count",
                sum(v.size for v in archive.values()) == PARAMETERS[m] == int(row["parameters"])
                and all(np.isfinite(v).all() for v in archive.values()))
        histories[(d, m, s)] = history
        checkpoints[(d, m, s)] = sha(directory / "best_params.npz")
    a.check("540 recorded epochs", sum(map(len, histories.values())) == 540)
    checks = load_json(run / "correctness_checks.json")
    a.check("all seven exact correctness groups recorded as passed", checks.get("passed") == CORRECTNESS
            and not checks.get("failed"))
    for d in DATASETS:
        split = load_npz(run / f"{d}_split_indices.npz")
        idx = load_npz(run / f"{d}_evaluation_indices.npz")
        a.check(d + ": disjoint complete train/validation partition", len(split["train"]) == 55000
                and len(split["validation"]) == 5000 and np.intersect1d(split["train"], split["validation"]).size == 0
                and np.array_equal(np.sort(np.r_[split["train"], split["validation"]]), np.arange(60000)))
        a.check(d + ": all 10000 official test IDs", np.array_equal(np.sort(split["test"]), np.arange(10000)))
        for field, count, bound in (("train_probe", 5000, 55000), ("robustness", 2000, 10000)):
            values = idx[field]
            a.check(d + ": " + field + " positions", values.shape == (count,)
                    and np.issubdtype(values.dtype, np.integer) and np.unique(values).size == count
                    and values.min() >= 0 and values.max() < bound)
    state.update(config=cfg, results=lookup, histories=histories, checkpoints=checkpoints)
    a.facts.update(training_runs=36, recorded_epoch_rows=540, correctness_groups_passed=7)


def verify_robustness(a, paths, state):
    rows = load_csv(paths["run"] / "robustness_per_seed.csv")
    conditions = {"clean": ("clean", 0.0, 0, 0, -1)}
    for radius in (1, 2):
        for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
            conditions[f"shift_dx{dx}_dy{dy}"] = ("translation", float(radius), dx, dy, -1)
    for i, sigma in enumerate((0.05, 0.10, 0.20)):
        conditions[f"noise_sigma{sigma:.2f}"] = ("noise", sigma, 0, 0, 3207 + i)
    lookup = {(*key(r), r["condition"]): r for r in rows}
    a.check("432 unique robustness evaluations", len(rows) == 432
            and set(lookup) == {(*k, condition) for k in GRID for condition in conditions}, {"found": len(rows)})
    for k, row in lookup.items():
        expected = conditions[row["condition"]]
        actual = (row["kind"], float(row["severity"]), int(row["dx"]), int(row["dy"]), int(row["noise_seed"]))
        clean = lookup[(*k[:3], "clean")]
        a.check("/".join(map(str, k)) + ": condition and same-subset drop", actual == expected
                and int(row["n"]) == 2000 and 0 <= float(row["accuracy"]) <= 1
                and float(row["loss"]) >= 0
                and near(row["accuracy_drop"], float(clean["accuracy"]) - float(row["accuracy"])))
    state["robustness"] = lookup
    a.facts["robustness_evaluations"] = 432


def verify_generated(a, paths, state):
    report = load_json(paths["metrics"])
    a.check("generated FULL identity", report["config_id"] == CONFIG_ID
            and report["config"] == state["config"])
    for field, expected in {"training_runs": 36, "recorded_epoch_rows": 540, "robustness_evaluations": 432,
                            "clean_model_summaries": 12, "robustness_model_severity_summaries": 84,
                            "paired_comparisons": 8, "correctness_groups_passed": 7}.items():
        a.check("generated count: " + field, report["counts"][field] == expected)
    a.check("generated correctness descriptions", report["correctness_groups"] == CORRECTNESS)
    results, histories = state["results"], state["histories"]
    clean = {(r["dataset"], r["model"]): r for r in report["clean_summary"]}
    raw_summary = load_csv(paths["run"] / "results_summary.csv")
    clean_csv = {(r["dataset"], r["model"]): r for r in raw_summary}
    a.check("12 clean summaries in JSON and CSV", len(report["clean_summary"]) == len(raw_summary) == 12
            and set(clean) == set(clean_csv) == {(d, m) for d in DATASETS for m in MODELS})
    generated_runs = {key(r): r for r in report["per_run"]}
    a.check("36 generated per-run records", len(report["per_run"]) == 36 and set(generated_runs) == GRID)
    for d in DATASETS:
        for m in MODELS:
            runs = [results[(d, m, s)] for s in SEEDS]
            selected = [histories[(d, m, s)][int(runs[s]["best_epoch"]) - 1] for s in SEEDS]
            expected = {
                "test_accuracy_percent": [100 * float(r["test_accuracy"]) for r in runs],
                "test_loss": [float(r["test_loss"]) for r in runs],
                "training_probe_accuracy_percent_at_selected_epoch": [100 * float(r["train_probe_accuracy"]) for r in selected],
                "validation_accuracy_percent_at_selected_epoch": [100 * float(r["val_accuracy"]) for r in selected],
                "best_validation_loss": [float(r["val_loss"]) for r in selected],
            }
            for field, values in expected.items():
                a.stats(f"{d}/{m}/{field}", values, clean[(d, m)][field])
            a.check(f"{d}/{m}: selected epochs", clean[(d, m)]["selected_epochs"]
                    == {str(s): int(runs[s]["best_epoch"]) for s in SEEDS})
            saved = clean_csv[(d, m)]
            a.check(f"{d}/{m}: raw CSV clean mean and sample SD", int(saved["seeds"]) == 3
                    and near(saved["test_accuracy_mean"], statistics.fmean(float(r["test_accuracy"]) for r in runs))
                    and near(saved["test_accuracy_std"], statistics.stdev(float(r["test_accuracy"]) for r in runs))
                    and near(saved["test_loss_mean"], statistics.fmean(float(r["test_loss"]) for r in runs)))
            curves = report["learning_curves"][d][m]
            a.check(f"{d}/{m}: learning-curve identities", curves["epoch"] == list(range(1, 16)) and curves["seeds"] == list(SEEDS))
            for metric in ("train_probe_loss", "val_loss", "train_probe_accuracy", "val_accuracy"):
                original = [[float(r[metric]) for r in histories[(d, m, s)]] for s in SEEDS]
                a.check(f"{d}/{m}/{metric}: all 15 curve means and sample SDs", all(
                    near(curves[metric]["mean"][i], statistics.fmean(v[i] for v in original))
                    and near(curves[metric]["sample_sd"][i], statistics.stdev(v[i] for v in original))
                    and all(near(curves[metric]["per_seed"][str(s)][i], original[s][i]) for s in SEEDS)
                    for i in range(15)))
            for s in SEEDS:
                r, g = runs[s], generated_runs[(d, m, s)]
                a.check(f"{d}/{m}/{s}: generated run values", near(g["test_accuracy_fraction"], r["test_accuracy"])
                        and near(g["test_accuracy_percent"], 100 * float(r["test_accuracy"]))
                        and near(g["test_loss"], r["test_loss"]) and g["best_epoch"] == int(r["best_epoch"])
                        and near(g["training_probe_accuracy_percent"], 100 * float(selected[s]["train_probe_accuracy"]))
                        and near(g["validation_accuracy_percent"], 100 * float(selected[s]["val_accuracy"])))
    robust = state["robustness"]
    robust_json = {(r["dataset"], r["model"], r["kind"], float(r["severity"])): r for r in report["robustness_summary"]}
    robust_rows = load_csv(paths["run"] / "robustness_summary.csv")
    robust_csv = {(r["dataset"], r["model"], r["kind"], float(r["severity"])): r for r in robust_rows}
    a.check("84 unique robustness summaries", len(report["robustness_summary"]) == len(robust_rows) == 84
            and set(robust_json) == set(robust_csv))
    for (d, m, kind, severity), saved in robust_json.items():
        values = []
        for s in SEEDS:
            chosen = [float(r["accuracy_drop"]) for k, r in robust.items() if k[:3] == (d, m, s)
                      and r["kind"] == ("clean" if severity == 0 else kind) and float(r["severity"]) == severity]
            a.check(f"{d}/{m}/{s}/{kind}/{severity}: correct averaging count", len(chosen) == (4 if kind == "translation" and severity else 1))
            values.append(100 * statistics.fmean(chosen))
        a.stats(f"{d}/{m}/{kind}/{severity}", values, saved["accuracy_drop_pp"])
        original = robust_csv[(d, m, kind, severity)]
        a.check(f"{d}/{m}/{kind}/{severity}: raw robustness CSV statistics", int(original["seeds"]) == 3
                and near(100 * float(original["accuracy_drop_mean"]), statistics.fmean(values))
                and near(100 * float(original["accuracy_drop_std"]), statistics.stdev(values)))
    pairs = {(r["dataset"], r["first_model"], r["second_model"]): r for r in report["paired_comparisons"]}
    pair_rows = load_csv(paths["run"] / "paired_architecture_comparisons.csv")
    pair_csv = {(r["dataset"], r["first_model"], r["second_model"]): r for r in pair_rows}
    a.check("eight paired comparison identities", len(report["paired_comparisons"]) == len(pair_rows) == 8
            and set(pairs) == set(pair_csv) == {(d, x, y) for d in DATASETS for x, y in PAIRS})
    for (d, x, y), saved in pairs.items():
        values = [100 * (float(results[(d, x, s)]["test_accuracy"]) - float(results[(d, y, s)]["test_accuracy"])) for s in SEEDS]
        a.stats(f"{d}/{x}-minus-{y}", values, saved["accuracy_difference_pp"])
        original = pair_csv[(d, x, y)]
        a.check(f"{d}/{x}-minus-{y}: raw paired CSV statistics", near(original["accuracy_difference_pp_mean"], statistics.fmean(values))
                and near(original["accuracy_difference_pp_std"], statistics.stdev(values)))
    a.facts["full_metrics_sha256"] = sha(paths["metrics"])


def verify_confirmation(a, paths, state):
    run, pilot = paths["run"], paths["pilot"]
    protocol = load_json(run / "confirmation_protocol.json")
    a.check("confirmation completed all 36 evaluations", protocol["status"] == "completed"
            and protocol["completed_evaluations"] == 36 and protocol["configuration_id"] == CONFIG_ID
            and protocol["training_performed"] is False and protocol["downloads_performed"] is False)
    a.check("confirmation source identity", protocol["source_sha256"] == sha(paths["source"]))
    for name in ("confirmation_per_seed.csv", "confirmation_summary.csv", "confirmation_paired_per_seed.csv", "confirmation_paired_summary.csv"):
        a.check(name + ": recorded output hash", protocol["output_sha256"][name] == sha(run / name))
    rows = load_csv(run / "confirmation_per_seed.csv")
    lookup = {key(r): r for r in rows}
    a.check("36 unique confirmation rows", len(rows) == 36 and set(lookup) == GRID)
    for k, row in lookup.items():
        a.check("/".join(map(str, k)) + ": 9500 confirmation examples and checkpoint identity", int(row["confirmation_n"]) == 9500
                and int(row["excluded_pilot_n"]) == 500 and 0 <= int(row["confirmation_correct"]) <= 9500
                and near(row["confirmation_accuracy"], int(row["confirmation_correct"]) / 9500)
                and float(row["confirmation_loss"]) >= 0 and row["checkpoint_sha256"] == state["checkpoints"][k]
                and int(row["best_epoch"]) == int(state["results"][k]["best_epoch"]))
    for d in DATASETS:
        full = load_npz(run / f"{d}_split_indices.npz")["test"]
        pilot_ids = load_npz(pilot / f"{d}_split_indices.npz")["test"]
        ids = load_npz(run / f"{d}_confirmation_indices.npz")
        kept, positions, excluded = ids["official_test_ids"], ids["full_test_positions"], ids["excluded_pilot_official_test_ids"]
        expected = np.flatnonzero(~np.isin(full, pilot_ids))
        a.check(d + ": exact 9500 IDs, zero pilot overlap and original order", kept.shape == (9500,)
                and np.unique(kept).size == 9500 and pilot_ids.shape == (500,) and np.unique(pilot_ids).size == 500
                and np.array_equal(positions, expected) and np.array_equal(kept, full[expected])
                and np.array_equal(excluded, pilot_ids) and np.intersect1d(kept, pilot_ids).size == 0
                and np.array_equal(np.sort(np.r_[kept, pilot_ids]), np.arange(10000)))
        record = protocol["datasets"][d]
        a.check(d + ": recorded confirmation identity", record["confirmation_n"] == 9500 and record["overlap_n"] == 0
                and record["confirmation_indices_sha256"] == sha(run / f"{d}_confirmation_indices.npz")
                and record["full_indices_sha256"] == sha(run / f"{d}_split_indices.npz")
                and record["pilot_indices_sha256"] == sha(pilot / f"{d}_split_indices.npz"))
        for filename in ("t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz"):
            fm = {r["filename"]: r["sha256"] for r in load_json(run / f"{d}_data_manifest.json")}
            pm = {r["filename"]: r["sha256"] for r in load_json(pilot / f"{d}_data_manifest.json")}
            recorded = {r["filename"]: r["sha256"] for r in record["cached_test_files"]}
            a.check(d + "/" + filename + ": matched official data hashes", fm[filename] == pm[filename] == recorded[filename])
    summary_rows = load_csv(run / "confirmation_summary.csv")
    summary = {(r["dataset"], r["model"]): r for r in summary_rows}
    a.check("12 confirmation model summaries", len(summary_rows) == 12 and set(summary) == {(d, m) for d in DATASETS for m in MODELS})
    for (d, m), row in summary.items():
        for metric in ("accuracy", "loss"):
            values = [float(lookup[(d, m, s)]["confirmation_" + metric]) for s in SEEDS]
            a.check(f"{d}/{m}: confirmation {metric} mean/sample SD", int(row["seeds"]) == 3
                    and int(row["confirmation_n"]) == 9500 and near(row[f"confirmation_{metric}_mean"], statistics.fmean(values))
                    and near(row[f"confirmation_{metric}_std"], statistics.stdev(values)))
    pairs = load_csv(run / "confirmation_paired_per_seed.csv")
    paired = {(r["dataset"], r["first_model"], r["second_model"], int(r["seed"])): r for r in pairs}
    summaries = load_csv(run / "confirmation_paired_summary.csv")
    a.check("24 paired confirmation rows and 8 summaries", len(pairs) == 24 and len(summaries) == 8
            and set(paired) == {(d, x, y, s) for d in DATASETS for x, y in PAIRS for s in SEEDS})
    for row in summaries:
        d, x, y = row["dataset"], row["first_model"], row["second_model"]
        values = [100 * (float(lookup[(d, x, s)]["confirmation_accuracy"]) - float(lookup[(d, y, s)]["confirmation_accuracy"])) for s in SEEDS]
        a.check(f"{d}/{x}-minus-{y}: confirmation pairing/statistics", all(near(paired[(d, x, y, s)]["accuracy_difference_pp"], values[s]) for s in SEEDS)
                and near(row["accuracy_difference_pp_mean"], statistics.fmean(values)) and near(row["accuracy_difference_pp_std"], statistics.stdev(values)))
    state["confirmation"] = protocol
    a.facts.update(confirmation_evaluations=36, confirmation_examples_per_dataset=9500, pilot_overlap_per_dataset=0)


def verify_notebook(a, paths, state):
    executed = load_json(paths["notebook"])
    if paths["original"].suffix == ".ipynb":
        original = load_json(paths["original"])
        a.check("pinned original Kaggle notebook SHA256", sha(paths["original"]) == ORIGINAL_NOTEBOOK_SHA256)
        old_code = [(i + 1, c) for i, c in enumerate(original["cells"]) if c["cell_type"] == "code"]
    else:
        a.check("pinned original Kaggle Python source SHA256", sha(paths["original"]) == ORIGINAL_SCRIPT_SHA256)
        old_code = [(i, {"source": source}) for i, source in script_cells(paths["original"]).items()]
    provenance = executed.get("metadata", {}).get("execution_provenance", {})
    a.check("notebook completed FULL execution metadata", provenance.get("status") == "completed"
            and provenance.get("mode") == "full" and bool(provenance.get("completed_utc"))
            and provenance.get("source_sha256") == sha(paths["source"]))
    new_code = [(i + 1, c) for i, c in enumerate(executed["cells"]) if c["cell_type"] == "code"]
    a.check("all 16 original code cells retained", len(old_code) == len(new_code) == 16
            and [i for i, _ in old_code] == [i for i, _ in new_code])
    source_cells = script_cells(paths["source"])
    mode_changes = 0
    for number, ((cell_number, old), (_, new)) in enumerate(zip(old_code, new_code), 1):
        expected = text(old).rstrip()
        if 'MODE = "quick"' in expected:
            a.check("single original MODE switch", expected.count('MODE = "quick"') == 1)
            expected = expected.replace('MODE = "quick"', 'MODE = "full"')
            mode_changes += 1
        a.check(f"code cell {cell_number}: exact source except MODE", text(new).rstrip() == expected == source_cells[cell_number])
        a.check(f"code cell {cell_number}: executed without saved errors", new["execution_count"] == number
                and not any(output.get("output_type") == "error" for output in new.get("outputs", [])))
    a.check("exactly one MODE-only code change", mode_changes == 1)
    confirmation = state["confirmation"]
    finalization = executed.get("metadata", {}).get("documentation_updated_after_execution")
    if finalization:
        records = [{"cell_number": i, "cell": cell} for i, cell in new_code]
        a.check("post-execution documentation preserves code/output identities", finalization["code_executed"] is False
                and finalization["code_cells_sha256_before"] == finalization["code_cells_sha256_after"] == canonical_sha(records)
                and finalization["notebook_sha256_before"] == confirmation["executed_notebook_sha256"]
                and finalization["environment_sha256"] == sha(paths["run"] / "environment.json")
                and finalization["confirmation_protocol_sha256"] == sha(paths["run"] / "confirmation_protocol.json"))
        audit = load_json(paths["finalization_audit"])
        a.check("saved notebook finalization audit chain", audit["status"] == "completed" and audit["code_executed"] is False
                and audit["notebook_sha256_before"] == finalization["notebook_sha256_before"]
                and audit["notebook_sha256_after"] == sha(paths["notebook"])
                and audit["code_cells_sha256_before"] == audit["code_cells_sha256_after"] == canonical_sha(records)
                and audit["confirmation_record_references_notebook_sha256"] == confirmation["executed_notebook_sha256"])
        original_location = Path(audit["original_backup"])
        candidates = [paths.get("notebook_backup"), paths["report"] / "execution/notebook_before_finalization" / original_location.name,
                      ROOT / "qa/notebook_before_finalization" / original_location.name, original_location]
        backup = next((p for p in candidates if p is not None and p.is_file()), None)
        a.check("pre-finalization notebook backup retained", backup is not None)
        a.check("backup hash matches confirmation-time notebook", sha(backup) == audit["notebook_sha256_before"])
        backup_notebook = load_json(backup)
        backup_records = [{"cell_number": i + 1, "cell": cell} for i, cell in enumerate(backup_notebook["cells"])
                          if cell["cell_type"] == "code"]
        a.check("entire code cells, outputs and execution counts preserved", backup_records == records)
        a.facts["documentation_updated_after_execution"] = True
    else:
        a.check("notebook equals confirmation-time notebook", sha(paths["notebook"]) == confirmation["executed_notebook_sha256"])
    environment = load_json(paths["run"] / "environment.json")
    a.check("FULL CPU environment recorded", environment["backend"] == "cpu" and environment["config_id"] == CONFIG_ID
            and environment["versions"]["jax"] == environment["versions"]["jaxlib"] == "0.11.1")
    a.facts.update(executed_notebook_sha256=sha(paths["notebook"]), source_script_sha256=sha(paths["source"]), source_changes="MODE only")


def verify_names_and_links(a, paths):
    report = paths["report"]
    main = (report / "main.tex").read_text(encoding="utf-8")
    for name, student_id in AUTHORS.items():
        a.check(name + ": exact title name and student ID", bool(re.search(re.escape(name) + r"\s*\(" + student_id + r"\)", main)))
    contributions = load_csv(report / "TEAM_CONTRIBUTIONS.csv")
    a.check("exact three names and IDs in contribution table", len(contributions) == 3
            and {r["name"]: r["student_id"] for r in contributions} == AUTHORS)
    links = load_json(report / "source_links.json")
    for field, expected in LINKS.items():
        a.check("recorded source identity: " + field, links[field] == expected)
    a.check("GitHub and versioned Kaggle links in report source", LINKS["github_notebook"] in main
            and LINKS["kaggle_development_notebook"] in main)
    a.check("source-link record identifies this FULL execution", links["full_execution"] ==
            "full_" + CONFIG_ID + "_" + load_json(paths["run"] / "environment.json")["run_started_utc"])
    a.facts["source_link_check_scope"] = "Saved exact source links and previously verified identifiers; no network request"
    if paths.get("pdf"):
        import fitz
        with fitz.open(paths["pdf"]) as document:
            first = " ".join(document[0].get_text().split())
            for name, student_id in AUTHORS.items():
                a.check(name + ": PDF first-page name and ID", name in first and student_id in first)
            urls = {link.get("uri") for page in document for link in page.get_links()}
            a.check("PDF contains both clickable source URLs", LINKS["github_notebook"] in urls
                    and LINKS["kaggle_development_notebook"] in urls)
            a.facts["pdf_pages"] = len(document)


def parse_paths():
    parser = argparse.ArgumentParser(description=__doc__)
    script_directory = Path(__file__).resolve().parent
    default_report = script_directory if (script_directory / "main.tex").is_file() else ROOT / "report_source"
    parser.add_argument("--report-dir", type=Path, default=default_report)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--pilot-dir", type=Path)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--notebook", type=Path)
    parser.add_argument("--source-script", type=Path)
    parser.add_argument("--original-notebook", "--original-source", dest="original_source", type=Path,
                        help="Pinned pilot notebook or extracted Python source")
    parser.add_argument("--finalization-audit", type=Path)
    parser.add_argument("--notebook-backup", type=Path, help="Optional explicit pre-finalization notebook backup")
    parser.add_argument("--pdf", type=Path, help="Optional final PDF: check first-page identities and live link annotations")
    parser.add_argument("--verbose", action="store_true", help="Include every successful check in stdout JSON")
    args = parser.parse_args()
    report = args.report_dir.resolve()
    def first(*candidates):
        return next((p for p in candidates if p.exists()), candidates[0])
    packaged_run = report / "evidence/full_run"
    run = args.run_dir or packaged_run
    if not args.run_dir and not packaged_run.exists() and (ROOT / "execution/active_run.json").exists():
        run = Path(load_json(ROOT / "execution/active_run.json")["output"])
    paths = {
        "report": report, "run": run,
        "pilot": args.pilot_dir or first(report / "evidence/pilot_run", report / "evidence/kaggle_run"),
        "metrics": args.metrics or report / "generated/full_metrics.json",
        "notebook": args.notebook or first(report / "execution/CNN_JAX_Full_Executed.ipynb", ROOT / "execution/CNN_JAX_Full_Executed.ipynb"),
        "source": args.source_script or first(report / "execution/CNN_JAX_Full.py", ROOT / "execution/CNN_JAX_Full.py"),
        "original": args.original_source or first(report / "execution/CNN_JAX_Kaggle_v360938570.ipynb",
                                                   report / "execution/provenance/CNN_JAX_Pilot_Source.py"),
        "finalization_audit": args.finalization_audit or first(report / "execution/notebook_finalization.json",
                                                              ROOT / "qa/notebook_finalization.json"),
    }
    if args.notebook_backup:
        paths["notebook_backup"] = args.notebook_backup
    if args.pdf:
        paths["pdf"] = args.pdf
    return {k: v.resolve() for k, v in paths.items()}, args.verbose


def main():
    paths, verbose = parse_paths()
    audit, state = Audit(), {}
    audit.scope("primary runs, checkpoint selection, indices and correctness", lambda: verify_training(audit, paths, state))
    audit.scope("robustness protocol and raw drops", lambda: verify_robustness(audit, paths, state))
    audit.scope("independent recomputation versus full_metrics.json and CSV summaries", lambda: verify_generated(audit, paths, state))
    audit.scope("confirmation identities, protocol and summaries", lambda: verify_confirmation(audit, paths, state))
    audit.scope("executed notebook and source preservation", lambda: verify_notebook(audit, paths, state))
    audit.scope("author identities and source links", lambda: verify_names_and_links(audit, paths))
    success = all(row["status"] == "passed" for row in audit.scopes)
    result = {"status": "passed" if success else "failed", "verified_utc": datetime.now(timezone.utc).isoformat(),
              "verification_script_sha256": sha(Path(__file__)), "paths": {k: str(v) for k, v in paths.items()},
              "read_only": True, "model_inference_performed": False, "training_performed": False,
              "jax_imported": "jax" in sys.modules,
              "checks_passed": sum(row["passed"] for row in audit.records), "scopes": audit.scopes,
              "facts": audit.facts, "failed_checks": [r for r in audit.records if not r["passed"]]}
    if verbose:
        result["checks"] = audit.records
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
