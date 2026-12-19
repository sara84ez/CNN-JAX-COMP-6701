"""Refresh completed-run notebook documentation without executing or changing code.

Run only after FULL execution and the separate confirmation evaluator finish.
The original notebook is backed up, and code-cell objects are hashed before
and after the documentation update. This script uses only the standard library.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]
MODELS = (
    "mlp", "cnn_max", "cnn_avg", "cnn_subsample", "cnn_max_gap",
    "cnn_no_pool_gap",
)
DATASETS = ("mnist", "fashion_mnist")
SEEDS = (0, 1, 2)
EXPECTED_CONFIG_ID = "37ddbf694e"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    return sha256_bytes(Path(path).read_bytes())


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def canonical_sha256(value):
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return sha256_bytes(payload)


def code_records(notebook):
    """Include the entire code cell, not just source or text outputs."""
    return [
        {"cell_number": index + 1, "cell": cell}
        for index, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code"
    ]


def run_key(row):
    return row["dataset"], row["model"], int(row["seed"])


def assert_grid(rows, expected, label):
    keys = [run_key(row) for row in rows]
    require(len(keys) == len(expected) and set(keys) == expected,
            f"{label}: expected the complete 36-run grid without duplicates")


def validate_completed_run(notebook, notebook_hash, run_dir, source_script):
    metadata = notebook.get("metadata", {})
    provenance = metadata.get("execution_provenance", {})
    require(provenance.get("status") == "completed",
            "Notebook execution is not completed; no files were changed")
    require(provenance.get("mode") == "full", "Notebook is not a FULL execution")
    require(provenance.get("completed_utc"), "Missing notebook completion time")
    require("documentation_updated_after_execution" not in metadata,
            "Notebook documentation is already finalized; use its saved audit record")
    code = code_records(notebook)
    require(bool(code), "Notebook contains no code cells")
    for record in code:
        cell = record["cell"]
        require(isinstance(cell.get("execution_count"), int),
                f"Code cell {record['cell_number']} has no execution count")
        require(not any(output.get("output_type") == "error"
                        for output in cell.get("outputs", [])),
                f"Code cell {record['cell_number']} contains an execution error")

    config = read_json(run_dir / "config.json")
    config_id = sha256_bytes(json.dumps(config, sort_keys=True).encode())[:10]
    require(config_id == EXPECTED_CONFIG_ID, "Unexpected FULL configuration")
    expected_settings = {
        "mode": "full", "train_n": 55000, "val_n": 5000, "test_n": 10000,
        "epochs": 15, "robustness_n": 2000, "train_probe_n": 5000,
        "models": list(MODELS), "datasets": list(DATASETS), "seeds": list(SEEDS),
    }
    for key, value in expected_settings.items():
        require(config.get(key) == value, f"Unexpected configuration field: {key}")

    environment = read_json(run_dir / "environment.json")
    require(environment.get("config_id") == config_id,
            "Environment and configuration IDs differ")
    require(environment.get("backend") == "cpu", "Expected the recorded CPU run")
    require(environment.get("devices"), "Missing recorded device information")
    require(environment.get("python") and environment.get("platform"),
            "Missing recorded Python or platform information")
    for package in ("numpy", "matplotlib", "jax", "jaxlib"):
        require(environment.get("versions", {}).get(package),
                f"Missing recorded version for {package}")
    source_hash = file_sha256(source_script)
    require(provenance.get("source_sha256") == source_hash,
            "The executed source and Python file hashes differ")

    expected = {(dataset, model, seed) for dataset in DATASETS
                for model in MODELS for seed in SEEDS}
    results = read_csv(run_dir / "results_per_seed.csv")
    assert_grid(results, expected, "Primary results")
    for row in results:
        require(int(row["test_n"]) == 10000, "Unexpected primary test count")
        run_folder = run_dir / row["dataset"] / f"{row['model']}_seed{row['seed']}"
        history = read_csv(run_folder / "history.csv")
        require([int(entry["epoch"]) for entry in history] == list(range(1, 16)),
                f"Incomplete epoch history: {run_folder}")
        require((run_folder / "best_params.npz").is_file(),
                f"Missing selected checkpoint: {run_folder}")
    robustness = read_csv(run_dir / "robustness_per_seed.csv")
    require(len(robustness) == 432, "Expected 432 robustness evaluations")
    require(Counter(run_key(row) for row in robustness)
            == Counter({key: 12 for key in expected}),
            "Incomplete robustness grid")
    require(all(int(row["n"]) == 2000 for row in robustness),
            "Unexpected robustness subset size")
    condition_keys = {(run_key(row), row["condition"]) for row in robustness}
    require(len(condition_keys) == 432, "Duplicate robustness conditions")
    checks = read_json(run_dir / "correctness_checks.json").get("passed", [])
    require(len(checks) == 7 and len(set(checks)) == 7,
            "Expected seven recorded passing correctness groups")

    confirmation_path = run_dir / "confirmation_protocol.json"
    confirmation = read_json(confirmation_path)
    require(confirmation.get("status") == "completed"
            and confirmation.get("completed_evaluations") == 36,
            "Confirmation evaluation is not completed; no files were changed")
    require(confirmation.get("configuration_id") == config_id,
            "Confirmation and FULL configuration IDs differ")
    require(confirmation.get("source_sha256") == source_hash,
            "Confirmation and executed source hashes differ")
    require(confirmation.get("executed_notebook_sha256") == notebook_hash,
            "Notebook differs from the version recorded by confirmation")
    confirmation_rows = read_csv(run_dir / "confirmation_per_seed.csv")
    assert_grid(confirmation_rows, expected, "Confirmation results")
    require(all(int(row["confirmation_n"]) == 9500
                and int(row["excluded_pilot_n"]) == 500
                for row in confirmation_rows), "Unexpected confirmation subsets")
    output_hashes = confirmation.get("output_sha256", {})
    for name in (
        "confirmation_per_seed.csv", "confirmation_summary.csv",
        "confirmation_paired_per_seed.csv", "confirmation_paired_summary.csv",
    ):
        require(output_hashes.get(name) == file_sha256(run_dir / name),
                f"Confirmation output hash mismatch: {name}")
    return config, environment, confirmation, len(checks)


def source_text(cell):
    source = cell["source"]
    return source if isinstance(source, str) else "".join(source)


def find_markdown(notebook, heading):
    matches = [(index, cell) for index, cell in enumerate(notebook["cells"])
               if cell["cell_type"] == "markdown"
               and source_text(cell).startswith(heading)]
    require(len(matches) == 1, f"Expected one Markdown cell headed {heading!r}")
    return matches[0]


def set_markdown(cell, text):
    cell["source"] = text if isinstance(cell["source"], str) else text.splitlines(True)


def update_markdown(notebook, config, environment, checks, evidence_link):
    index, cell = find_markdown(notebook, "## 15. Main comparisons and interpretation")
    old_sentence = "These are the questions I need to answer using the actual numbers and plots:"
    new_sentence = "The report analyzes the following questions using the recorded numbers and plots:"
    text = source_text(cell)
    require(text.count(old_sentence) == 1, "The comparison-introduction text has changed")
    set_markdown(cell, text.replace(old_sentence, new_sentence))
    modified = [index + 1]

    index, cell = find_markdown(notebook, "## 16. Differences from the original LeNet-5")
    original = (
        "With the original 32×32 input, C5 is a convolution that produces 120 outputs. "
        "Here, I flatten the features and use Dense120. I need to include this "
        "architectural difference in the report."
    )
    replacement = (
        "With the original 32×32 input, C5 is a convolution over the 5×5 S4 feature "
        "maps and produces 1×1×120 outputs. Here, the 28×28 input leaves 4×4×16 "
        "features, which are flattened to 256 values before Dense120. This adaptation "
        "changes the input geometry and the final feature-extraction stage."
    )
    text = source_text(cell)
    require(text.count(original) == 1, "The LeNet comparison text has changed")
    set_markdown(cell, text.replace(original, replacement))
    modified.append(index + 1)

    index, cell = find_markdown(notebook, "## 18. Final checklist")
    evidence = evidence_link.rstrip("/")
    python_version = environment["python"].split()[0]
    jax_version = environment["versions"]["jax"]
    completed_date = notebook["metadata"]["execution_provenance"]["completed_utc"][:10]
    run_id = f"full_{environment['config_id']}_{environment['run_started_utc']}"
    summary = f"""## 18. Completed FULL experiment

The FULL execution completed on {completed_date} (UTC), using Python {python_version}, JAX {jax_version}, and the recorded CPU backend. Run identifier: `{run_id}`.

- **Training:** 36 runs cover six models, two datasets, and seeds 0, 1, and 2. Each run uses {config['train_n']:,} training images, {config['val_n']:,} validation images, and {config['epochs']} epochs. The checkpoint with the lowest validation cross-entropy is evaluated on all {config['test_n']:,} official test images. Test scores do not select the checkpoint.
- **Correctness:** all {checks} recorded correctness groups passed before training.
- **Robustness:** 432 clean or perturbed evaluations use the same {config['robustness_n']:,}-image subset per dataset. Drops are relative to that subset's clean accuracy. Translation directions are averaged within each training seed.
- **Additional confirmation:** the separate evaluator assessed all 36 saved checkpoints on the 9,500 official test images outside each dataset's 500-image pilot subset. This subset is part of the primary test set; it is not an independent test dataset.
- **Interpretation:** tables report the mean and sample standard deviation across three seeds. This describes variation on fixed data splits, not a confidence interval or a significance test. Filters and feature maps support qualitative observations.

### Results and reproduction

[Primary results]({evidence}/results_per_seed.csv) · [Robustness results]({evidence}/robustness_per_seed.csv) · [Confirmation results]({evidence}/confirmation_per_seed.csv) · [Configuration]({evidence}/config.json) · [Recorded environment]({evidence}/environment.json) · [Reproduction instructions](../README.txt)

Development links: [GitHub project](https://github.com/sara84ez/CNN-JAX-COMP-6701) · [Kaggle project notebook](https://www.kaggle.com/code/saraezati/cnn-jax?scriptVersionId=380101859).
"""
    set_markdown(cell, summary)
    modified.append(index + 1)
    return modified


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path,
                        default=ROOT / "execution/CNN_JAX_Full_Executed.ipynb")
    parser.add_argument("--run-dir", type=Path,
                        help="Completed FULL run; default: execution/active_run.json")
    parser.add_argument("--source-script", type=Path,
                        default=ROOT / "execution/CNN_JAX_Full.py")
    parser.add_argument("--backup-dir", type=Path,
                        default=ROOT / "qa/notebook_before_finalization")
    parser.add_argument("--audit-file", type=Path,
                        default=ROOT / "qa/notebook_finalization.json")
    parser.add_argument("--evidence-link", default="../evidence/full_run",
                        help="Relative Markdown link in the final source bundle")
    return parser.parse_args()


def main():
    args = parse_args()
    notebook_path = args.notebook.resolve()
    run_dir = (args.run_dir or Path(
        read_json(ROOT / "execution/active_run.json")["output"]
    )).resolve()
    before_bytes = notebook_path.read_bytes()
    before_hash = sha256_bytes(before_bytes)
    original = json.loads(before_bytes)
    before_code = code_records(original)
    before_code_hash = canonical_sha256(before_code)
    config, environment, confirmation, checks = validate_completed_run(
        original, before_hash, run_dir, args.source_script.resolve()
    )

    notebook = deepcopy(original)
    changed_cells = update_markdown(
        notebook, config, environment, checks, args.evidence_link
    )
    metadata = notebook["metadata"]
    for old_platform in ("kaggle", "colab"):
        metadata.pop(old_platform, None)
    metadata.setdefault("language_info", {})["version"] = environment["python"].split()[0]
    metadata["execution_environment"] = deepcopy(environment)
    metadata["local_validation"] = {
        "mode": "full", "full_mode_executed": True,
        "backend": environment["backend"],
        "jax_version": environment["versions"]["jax"],
        "jaxlib_version": environment["versions"]["jaxlib"],
        "training_runs": 36, "robustness_evaluations": 432,
        "training_seeds": config["seeds"], "epochs_per_run": config["epochs"],
        "recorded_correctness_groups_passed": checks,
        "confirmation_evaluations": confirmation["completed_evaluations"],
        "confirmation_examples_per_dataset": 9500,
    }
    updated_utc = datetime.now(timezone.utc).isoformat()
    metadata["documentation_updated_after_execution"] = {
        "updated_utc": updated_utc,
        "scope": "notebook-level metadata and existing Markdown cells only",
        "modified_markdown_cells_1_based": changed_cells,
        "code_executed": False,
        "notebook_sha256_before": before_hash,
        "code_cells_sha256_before": before_code_hash,
        "code_cells_sha256_after": canonical_sha256(code_records(notebook)),
        "environment_sha256": file_sha256(run_dir / "environment.json"),
        "confirmation_protocol_sha256": file_sha256(run_dir / "confirmation_protocol.json"),
        "finalization_script_sha256": file_sha256(Path(__file__)),
    }
    require(code_records(notebook) == before_code, "A code cell was changed")
    require(canonical_sha256(code_records(notebook)) == before_code_hash,
            "Code-cell hash changed")
    after_bytes = (json.dumps(notebook, ensure_ascii=False, indent=1) + "\n").encode("utf-8")
    reparsed = json.loads(after_bytes)
    require(code_records(reparsed) == before_code,
            "Serialization changed a code cell, execution count, or output")
    require(canonical_sha256(code_records(reparsed)) == before_code_hash,
            "Serialized code-cell hash changed")
    require(notebook_path.read_bytes() == before_bytes,
            "Notebook changed while preparing the update; no files were changed")

    args.backup_dir.mkdir(parents=True, exist_ok=True)
    backup = args.backup_dir / f"{notebook_path.stem}.before_documentation_{before_hash[:12]}.ipynb"
    if backup.exists():
        require(file_sha256(backup) == before_hash, "Conflicting notebook backup")
    else:
        shutil.copy2(notebook_path, backup)
    require(file_sha256(backup) == before_hash, "Notebook backup hash mismatch")
    atomic_write(notebook_path, after_bytes)
    require(code_records(read_json(notebook_path)) == before_code,
            "Written notebook failed its code-cell preservation check")
    audit = {
        "status": "completed", "updated_utc": updated_utc,
        "notebook": str(notebook_path), "original_backup": str(backup.resolve()),
        "run_directory": str(run_dir), "code_cell_count": len(before_code),
        "notebook_sha256_before": before_hash,
        "notebook_sha256_after": file_sha256(notebook_path),
        "code_cells_sha256_before": before_code_hash,
        "code_cells_sha256_after": canonical_sha256(code_records(read_json(notebook_path))),
        "modified_markdown_cells_1_based": changed_cells,
        "code_executed": False,
        "confirmation_record_references_notebook_sha256": confirmation["executed_notebook_sha256"],
    }
    atomic_write(args.audit_file.resolve(),
                 (json.dumps(audit, indent=2) + "\n").encode("utf-8"))
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
