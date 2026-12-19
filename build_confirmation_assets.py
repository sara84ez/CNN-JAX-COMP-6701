#!/usr/bin/env python3
"""Build the confirmation table and runtime paragraph from completed evidence.

Run after both the FULL notebook and its separate confirmation evaluation have
completed. No JAX, model inference, training, or notebook execution is used.
The original notebook or its documented metadata/Markdown finalization is
accepted when the confirmation-time file hash and unchanged code-cell hash
chain can be verified.

Packaged defaults:
    python build_confirmation_assets.py

Explicit inputs:
    python build_confirmation_assets.py --run-dir evidence/full_run \
        --notebook execution/CNN_JAX_Full_Executed.ipynb

Outputs are generated/full_confirmation_rows.tex, generated/full_runtime.tex,
and generated/full_supplementary_provenance.json beside this script.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile


ROOT = Path(__file__).resolve().parent
DATASETS = ("mnist", "fashion_mnist")
MODELS = {
    "mlp": "MLP",
    "cnn_max": "CNN max",
    "cnn_avg": "CNN average",
    "cnn_subsample": "CNN subsample",
    "cnn_max_gap": "CNN max GAP",
    "cnn_no_pool_gap": "CNN no pool GAP",
}
SEEDS = (0, 1, 2)
EXPECTED_KEYS = {
    (dataset, model, seed) for dataset in DATASETS for model in MODELS for seed in SEEDS
}


def numeric(value) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite number, found {value!r}")
    return result


def integer(value) -> int:
    result = numeric(value)
    if not result.is_integer():
        raise ValueError(f"Expected an integer, found {value!r}")
    return int(result)


def close(first, second) -> bool:
    return math.isclose(numeric(first), numeric(second), rel_tol=1e-9, abs_tol=1e-12)


def mean_sd(values) -> dict:
    values = [numeric(value) for value in values]
    if len(values) != 3:
        raise ValueError("Every model summary must contain exactly three training seeds.")
    return {
        "mean": statistics.fmean(values),
        "sample_sd": statistics.stdev(values),
        "per_seed": {str(seed): value for seed, value in zip(SEEDS, values)},
    }


def code_records_sha256(notebook) -> str:
    records = [
        {"cell_number": index + 1, "cell": cell}
        for index, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code"
    ]
    if not records:
        raise ValueError("The executed notebook contains no code cells.")
    payload = json.dumps(
        records, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def timestamp(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError(f"Recorded execution timestamp lacks a timezone: {value}")
    return result.astimezone(timezone.utc)


def tex_escape(value) -> str:
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in str(value))


class Audit:
    def __init__(self):
        self.sources = {}
        self.checks = []

    def require(self, name, condition, detail=None):
        record = {"name": name, "passed": bool(condition)}
        if detail is not None:
            record["detail"] = detail
        self.checks.append(record)
        if not condition:
            raise ValueError(f"{name}: {detail}")

    def read(self, name, path):
        data = path.read_bytes()
        self.sources[name] = {
            "path": os.path.relpath(path, ROOT),
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        }
        return data

    def json(self, name, path):
        return json.loads(self.read(name, path).decode("utf-8"))

    def csv(self, name, path, required):
        reader = csv.DictReader(io.StringIO(self.read(name, path).decode("utf-8")))
        self.require(name + ": CSV columns", set(required).issubset(reader.fieldnames or []))
        rows = list(reader)
        self.require(
            name + ": complete nonempty CSV rows",
            bool(rows) and all(
                None not in row and all(value is not None for value in row.values())
                for row in rows
            ),
        )
        return rows


def build(run_dir: Path, notebook_path: Path) -> tuple[dict, dict[str, str]]:
    audit = Audit()
    config = audit.json("config", run_dir / "config.json")
    environment = audit.json("environment", run_dir / "environment.json")
    protocol = audit.json("confirmation_protocol", run_dir / "confirmation_protocol.json")
    notebook = audit.json("executed_notebook", notebook_path)
    execution = notebook.get("metadata", {}).get("execution_provenance", {})
    config_id = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:10]
    audit.require(
        "completed FULL configuration",
        config.get("mode") == "full" and config.get("epochs") == 15
        and config.get("test_n") == 10000
        and config.get("seeds") == list(SEEDS)
        and config.get("models") == list(MODELS)
        and config.get("datasets") == list(DATASETS),
    )
    audit.require(
        "configuration identity across evidence",
        environment.get("config_id") == config_id
        and protocol.get("configuration_id") == config_id
        and protocol.get("configuration_sha256") == audit.sources["config"]["sha256"],
    )
    audit.require(
        "completed notebook execution",
        execution.get("status") == "completed"
        and execution.get("mode") == "full"
        and bool(execution.get("started_utc"))
        and bool(execution.get("completed_utc")),
    )
    audit.require(
        "completed confirmation evaluation",
        protocol.get("status") == "completed"
        and protocol.get("completed_evaluations") == 36
        and protocol.get("summary_rows") == 12
        and protocol.get("training_performed") is False,
    )
    audit.require(
        "confirmation and notebook share the executed numerical source",
        bool(execution.get("source_sha256"))
        and protocol.get("source_sha256") == execution["source_sha256"],
    )
    code_hash = code_records_sha256(notebook)
    finalization = notebook.get("metadata", {}).get("documentation_updated_after_execution")
    if finalization is not None:
        audit.require(
            "documented notebook finalization preserves confirmation-time code and outputs",
            isinstance(finalization, dict)
            and finalization.get("code_executed") is False
            and finalization.get("notebook_sha256_before") == protocol.get("executed_notebook_sha256")
            and finalization.get("code_cells_sha256_before")
            == finalization.get("code_cells_sha256_after") == code_hash
            and finalization.get("environment_sha256") == audit.sources["environment"]["sha256"]
            and finalization.get("confirmation_protocol_sha256") == audit.sources["confirmation_protocol"]["sha256"],
        )
        identity_mode = "documented metadata/Markdown finalization; complete code-cell objects preserved"
    else:
        audit.require(
            "provided notebook equals the confirmation-time notebook",
            protocol.get("executed_notebook_sha256")
            == audit.sources["executed_notebook"]["sha256"],
        )
        identity_mode = "unchanged confirmation-time notebook"
    notebook_identity = {
        "mode": identity_mode,
        "provided_notebook_sha256": audit.sources["executed_notebook"]["sha256"],
        "confirmation_time_notebook_sha256": protocol["executed_notebook_sha256"],
        "code_cell_records_sha256": code_hash,
        "code_hash_serialization": "Entire code-cell objects with one-based cell numbers; json.dumps(sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False), UTF-8.",
        "documentation_updated_after_execution": finalization,
    }
    versions = environment.get("versions", {})
    audit.require(
        "recorded numerical and plotting versions",
        all(isinstance(versions.get(name), str) and versions[name]
            for name in ("numpy", "matplotlib", "jax", "jaxlib"))
        and isinstance(environment.get("python"), str) and bool(environment["python"].split())
        and isinstance(environment.get("backend"), str) and bool(environment["backend"])
        and isinstance(environment.get("devices"), list) and bool(environment["devices"])
        and all(isinstance(device, str) and device for device in environment["devices"]),
    )
    confirmation_runtime = protocol.get("runtime", {})
    audit.require(
        "confirmation JAX versions and backend match training",
        confirmation_runtime.get("backend") == environment["backend"]
        and all(confirmation_runtime.get("versions", {}).get(name) == versions[name]
                for name in ("jax", "jaxlib")),
    )
    for dataset in DATASETS:
        record = protocol.get("datasets", {}).get(dataset, {})
        audit.require(
            dataset + ": recorded confirmation sample plan",
            record.get("official_test_n") == 10000
            and record.get("confirmation_n") == 9500
            and record.get("excluded_pilot_n") == 500
            and record.get("overlap_n") == 0,
        )

    training = audit.csv(
        "training_results", run_dir / "results_per_seed.csv",
        ("dataset", "model", "seed", "parameters", "best_epoch", "test_n",
         "training_seconds_including_jit_and_validation"),
    )
    training_by_key = {
        (row["dataset"], row["model"], integer(row["seed"])): row for row in training
    }
    audit.require(
        "36 unique training rows",
        len(training) == 36 and set(training_by_key) == EXPECTED_KEYS,
    )
    confirmation = audit.csv(
        "confirmation_per_seed", run_dir / "confirmation_per_seed.csv",
        ("dataset", "model", "seed", "parameters", "best_epoch", "confirmation_n",
         "excluded_pilot_n", "confirmation_correct", "confirmation_accuracy",
         "confirmation_loss", "checkpoint_sha256"),
    )
    confirmation_by_key = {
        (row["dataset"], row["model"], integer(row["seed"])): row for row in confirmation
    }
    audit.require(
        "36 unique confirmation rows",
        len(confirmation) == 36 and set(confirmation_by_key) == EXPECTED_KEYS,
    )
    saved_summary = audit.csv(
        "confirmation_summary", run_dir / "confirmation_summary.csv",
        ("dataset", "model", "parameters", "seeds", "confirmation_n",
         "confirmation_accuracy_mean", "confirmation_accuracy_std",
         "confirmation_loss_mean", "confirmation_loss_std"),
    )
    summary_by_key = {(row["dataset"], row["model"]): row for row in saved_summary}
    audit.require(
        "12 unique confirmation summaries",
        len(saved_summary) == 12
        and set(summary_by_key) == {(dataset, model) for dataset in DATASETS for model in MODELS},
    )
    for key, filename in (
        ("confirmation_per_seed", "confirmation_per_seed.csv"),
        ("confirmation_summary", "confirmation_summary.csv"),
    ):
        audit.require(
            filename + ": hash matches completed confirmation protocol",
            protocol.get("output_sha256", {}).get(filename) == audit.sources[key]["sha256"],
        )
    per_seed_records = []
    training_timers = []
    for dataset in DATASETS:
        for model in MODELS:
            for seed in SEEDS:
                key = (dataset, model, seed)
                trained, confirmed = training_by_key[key], confirmation_by_key[key]
                accuracy = numeric(confirmed["confirmation_accuracy"])
                correct = integer(confirmed["confirmation_correct"])
                elapsed = numeric(trained["training_seconds_including_jit_and_validation"])
                audit.require(
                    f"{dataset}/{model}/{seed}: sample sizes, checkpoint selection, and metrics",
                    integer(trained["test_n"]) == 10000
                    and integer(confirmed["confirmation_n"]) == 9500
                    and integer(confirmed["excluded_pilot_n"]) == 500
                    and integer(confirmed["parameters"]) == integer(trained["parameters"])
                    and integer(confirmed["best_epoch"]) == integer(trained["best_epoch"])
                    and 1 <= integer(confirmed["best_epoch"]) <= 15
                    and 0 <= correct <= 9500 and 0 <= accuracy <= 1
                    and close(accuracy, correct / 9500)
                    and numeric(confirmed["confirmation_loss"]) >= 0
                    and elapsed > 0,
                )
                training_timers.append(elapsed)
                per_seed_records.append({
                    "dataset": dataset, "model": model, "seed": seed,
                    "parameters": integer(confirmed["parameters"]),
                    "best_epoch": integer(confirmed["best_epoch"]),
                    "confirmation_n": 9500, "excluded_pilot_n": 500,
                    "confirmation_correct": correct,
                    "confirmation_accuracy_fraction": accuracy,
                    "confirmation_loss": numeric(confirmed["confirmation_loss"]),
                    "checkpoint_sha256_recorded_by_evaluator": confirmed["checkpoint_sha256"],
                    "training_seconds_including_jit_and_validation": elapsed,
                })

    recomputed = []
    table_values = {}
    for dataset in DATASETS:
        for model in MODELS:
            rows = [confirmation_by_key[(dataset, model, seed)] for seed in SEEDS]
            accuracy = mean_sd([row["confirmation_accuracy"] for row in rows])
            loss = mean_sd([row["confirmation_loss"] for row in rows])
            saved = summary_by_key[(dataset, model)]
            audit.require(
                f"{dataset}/{model}: independent confirmation mean and sample SD",
                integer(saved["seeds"]) == 3 and integer(saved["confirmation_n"]) == 9500
                and all(integer(row["parameters"]) == integer(saved["parameters"]) for row in rows)
                and close(saved["confirmation_accuracy_mean"], accuracy["mean"])
                and close(saved["confirmation_accuracy_std"], accuracy["sample_sd"])
                and close(saved["confirmation_loss_mean"], loss["mean"])
                and close(saved["confirmation_loss_std"], loss["sample_sd"]),
            )
            recomputed.append({
                "dataset": dataset, "model": model, "n_seeds": 3,
                "confirmation_n_per_seed": 9500,
                "accuracy_fraction": accuracy, "loss": loss,
                "accuracy_percent_mean": 100 * accuracy["mean"],
                "accuracy_percent_sample_sd": 100 * accuracy["sample_sd"],
            })
            table_values[(dataset, model)] = (
                100 * numeric(saved["confirmation_accuracy_mean"]),
                100 * numeric(saved["confirmation_accuracy_std"]),
            )

    notebook_start = timestamp(execution["started_utc"])
    notebook_end = timestamp(execution["completed_utc"])
    notebook_wall = (notebook_end - notebook_start).total_seconds()
    confirmation_start = timestamp(protocol["started_utc"])
    confirmation_end = timestamp(protocol["completed_utc"])
    confirmation_elapsed = numeric(protocol["elapsed_seconds"])
    training_total = math.fsum(training_timers)
    audit.require(
        "valid recorded execution durations",
        notebook_wall > 0 and confirmation_elapsed > 0
        and confirmation_end > confirmation_start
        and confirmation_start >= notebook_end
        and training_total <= notebook_wall + 1.0,
    )
    python_version = environment["python"].split()[0]
    device_label = "device" if len(environment["devices"]) == 1 else "devices"
    device_text = ", ".join(environment["devices"])
    common_start = (
        f"The recorded environment used Python {python_version}, NumPy {versions['numpy']}, "
        f"Matplotlib {versions['matplotlib']}, JAX {versions['jax']}, and JAXlib {versions['jaxlib']}, "
    )
    common_end = (
        f"Notebook wall duration between its recorded start and completion timestamps was "
        f"{notebook_wall / 60:.2f} minutes. The 36 training-loop timers summed to "
        f"{training_total / 60:.2f} minutes; this is distinct from notebook wall time "
        "and excludes test scoring, robustness, and visualization. "
        f"The separately timed confirmation stage took {confirmation_elapsed / 60:.2f} minutes."
    )
    runtime_plain = (
        common_start + f"with backend {environment['backend']} and {device_label} {device_text}. "
        + common_end
    )
    runtime_tex = (
        tex_escape(common_start)
        + "with backend \\texttt{" + tex_escape(environment["backend"])
        + "} and " + device_label + " \\texttt{" + tex_escape(device_text) + "}. "
        + tex_escape(common_end) + "\n"
    )
    table_rows = []
    for model, label in MODELS.items():
        cells = [label]
        for dataset in DATASETS:
            mean, spread = table_values[(dataset, model)]
            cells.append(r"\ensuremath{" + f"{mean:.2f}" + r" \pm " + f"{spread:.2f}" + "}")
        table_rows.append(" & ".join(cells) + r"\\")
    table_tex = (
        "% Generated by build_confirmation_assets.py from completed confirmation evidence.\n"
        "% Columns: model; MNIST accuracy (%); Fashion-MNIST accuracy (%).\n"
        "% Entries are mean +/- sample SD across seeds 0, 1, 2; 9500 examples per seed.\n"
        + "\n".join(table_rows) + "\n"
    )
    table_macro_tex = (
        "% Table macro for expansion inside tabularx.\n"
        + "\\newcommand{\\FullConfirmationRows}{%\n"
        + "\n".join(table_rows) + "%\n}\n"
    )
    provenance = {
        "schema_version": 1,
        "generator": Path(__file__).name,
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "configuration_id": config_id,
        "run_started_utc": environment.get("run_started_utc"),
        "notebook_execution_provenance": execution,
        "notebook_identity": notebook_identity,
        "sources": audit.sources,
        "validation_checks": audit.checks,
        "validation_scope": (
            "Independent CSV aggregation with Python statistics.stdev (sample SD, ddof=1), "
            "sample-count and completed-run identity checks, and runtime calculations. "
            "The recorded confirmation protocol supplies checkpoint and exclusion checks; "
            "this generator does not rerun inference or independently reconstruct predictions."
        ),
        "confirmation_summary_recomputed": recomputed,
        "confirmation_per_seed": per_seed_records,
        "timing_calculations": {
            "notebook_started_utc": execution["started_utc"],
            "notebook_completed_utc": execution["completed_utc"],
            "notebook_wall_seconds": notebook_wall,
            "notebook_wall_minutes": notebook_wall / 60,
            "notebook_wall_definition": "Difference between completed notebook metadata execution_provenance timestamps.",
            "training_timer_count": len(training_timers),
            "training_timer_seconds_by_row": training_timers,
            "training_timer_sum_seconds": training_total,
            "training_timer_sum_minutes": training_total / 60,
            "training_timer_definition": "math.fsum of the 36 results_per_seed.csv training_seconds_including_jit_and_validation values; not an independently measured end-to-end wall duration.",
            "confirmation_started_utc": protocol["started_utc"],
            "confirmation_completed_utc": protocol["completed_utc"],
            "confirmation_elapsed_seconds": confirmation_elapsed,
            "confirmation_elapsed_minutes": confirmation_elapsed / 60,
            "confirmation_elapsed_definition": "Recorded confirmation_protocol.json elapsed_seconds from the evaluator's separate monotonic timer; excludes its initial preflight/import setup.",
        },
        "recorded_training_environment": environment,
        "recorded_confirmation_runtime": confirmation_runtime,
        "runtime_paragraph_plain_text": runtime_plain,
        "runtime_paragraph_word_count": len(runtime_plain.split()),
        "display_precision": {"accuracy_percent_decimal_places": 2, "timing_minutes_decimal_places": 2},
        "outputs": [
            "generated/full_confirmation_rows.tex",
            "generated/full_confirmation_macros.tex",
            "generated/full_runtime.tex",
            "generated/full_supplementary_provenance.json",
        ],
    }
    return provenance, {
        "full_confirmation_rows.tex": table_tex,
        "full_confirmation_macros.tex": table_macro_tex,
        "full_runtime.tex": "% Generated from recorded environment and execution timings.\n" + runtime_tex,
        "full_supplementary_provenance.json": json.dumps(provenance, indent=2, allow_nan=False) + "\n",
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-dir", type=Path, default=ROOT / "evidence/full_run")
    parser.add_argument("--notebook", type=Path, default=ROOT / "execution/CNN_JAX_Full_Executed.ipynb")
    args = parser.parse_args(argv)
    try:
        provenance, outputs = build(
            args.run_dir.expanduser().resolve(), args.notebook.expanduser().resolve()
        )
        generated = ROOT / "generated"
        generated.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".supplementary-", dir=generated) as temporary:
            stage = Path(temporary)
            for filename, text in outputs.items():
                (stage / filename).write_text(text, encoding="utf-8")
            for filename in outputs:
                os.replace(stage / filename, generated / filename)
        print(json.dumps({
            "status": "complete", "configuration_id": provenance["configuration_id"],
            "confirmation_evaluations": 36, "confirmation_model_summaries": 12,
            "checks_passed": len(provenance["validation_checks"]),
            "runtime_paragraph_words": provenance["runtime_paragraph_word_count"],
            "outputs": provenance["outputs"],
        }, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(
            "Supplementary assets were not generated. Complete the notebook and "
            "confirmation evaluation, then resolve this evidence check:\n" + str(error),
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
