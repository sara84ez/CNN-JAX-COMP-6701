COMP6701 FINAL REPORT — FULL EXPERIMENT AND REPRODUCTION
Convolution and Pooling in Small Image Classifiers

Team
  Laxmipathiraj Venkatasalapathi — 40325509
  Khadijeh Ezzati — 40295160
  Jaskaran Singh — 40351380

1. REPORT AND EVIDENCE

COMP6701_Final_Report.pdf is the reading/submission document. Its main body
has four pages; references, appendices and the checklist follow separately.
This source bundle contains the LaTeX files, figures, reproduction code and
experiment records needed to inspect or rebuild the report.

All reported FULL measurements come from evidence/full_run/. The earlier
pilot's split indices, configuration and dataset hash manifests are retained
separately in evidence/pilot_run/ to identify previously inspected test
examples. Pilot measurements are not used as FULL results.

Paths are relative to the directory containing main.tex:

  main.tex, related_work.tex, final_appendix.tex, checklist.tex
    Main text, literature review, supplementary methods/results and checklist.
  bib.bib, neurips_2025.sty
    References and the supplied report style.
  build_full_assets.py
    Builds numerical tables and learning curves from saved FULL evidence.
  make_full_feature_maps.py
    Builds the main feature panel and readable appendix panels from saved PNGs.
  build_confirmation_assets.py
    Builds confirmation-table rows and runtime text from saved FULL records.
  verify_final_package.py
    Independently checks the bundled records and derived metrics; optional PDF checks.
  generated/, figures/
    Derived numerical assets and report figures.
  execution/CNN_JAX_Full_Executed.ipynb
    FULL notebook with recorded cell outputs.
  execution/CNN_JAX_Full.py
    The corresponding sequential Python implementation with MODE="full".
  execution/evaluate_confirmation.py
    Checkpoint evaluator for the test examples outside the pilot test subset.
  execution/requirements-recorded.txt
    Recorded Python-package versions.
  execution/full_protocol.json
    Protocol and source hash recorded before the FULL execution.
  evidence/full_run/
    Configuration, environment, histories, selected checkpoints, split and
    evaluation indices, data hashes, correctness checks and result tables.
  evidence/pilot_run/
    Pilot split indices, configuration and dataset hash manifests for the
    overlap audit and confirmation checks.

Within evidence/full_run/, each dataset/model_seedN/ directory contains
history.csv, summary.json and best_params.npz, with N equal to 0, 1 or 2.
The dataset directories are mnist/ and fashion_mnist/. The report uses the
checkpoint selected by minimum validation cross-entropy within each run.

2. PROJECT LINKS AND EXECUTION IDENTITY

GitHub repository:
https://github.com/sara84ez/CNN-JAX-COMP-6701

GitHub notebook:
https://github.com/sara84ez/CNN-JAX-COMP-6701/blob/main/cnn-jax.ipynb

GitHub source revision:
https://github.com/sara84ez/CNN-JAX-COMP-6701/blob/e3d9e3642a677ce1fdbe2ba7e72b7e0d5d0adad0/cnn-jax.ipynb

Kaggle project notebook:
https://www.kaggle.com/code/saraezati/cnn-jax?scriptVersionId=380101859

Earlier pilot notebook, retained for provenance of the pilot split:
https://www.kaggle.com/code/saraezati/cnn-jax?scriptVersionId=360938570

FULL run identifier:
  full_37ddbf694e_20261219T064553867690Z
Configuration identifier:
  37ddbf694e
Recorded start (UTC):
  2026-12-19 06:45:53.867690

The public development notebook selects MODE="quick" by default and also
defines the FULL configuration. The supplied execution copy selects
MODE="full"; the numerical model, data, training and evaluation routines are
retained. The bundled executed notebook and Python file identify the FULL
execution used by this report. The FULL runtime uses JAX's CPU backend; the
earlier Kaggle pilot used a GPU. Use the bundled FULL execution records as the
numerical source for this report.

3. FULL PROTOCOL AND METRIC DEFINITIONS

The FULL configuration uses all six implemented models on MNIST and
Fashion-MNIST, with the following settings for each dataset:

  Training examples:        55,000
  Validation examples:       5,000
  Primary test examples:    10,000
  Epoch budget per run:        15
  Training seeds:          0, 1, 2
  Batch size:                 128
  Adam learning rate:       0.001
  Adam beta1 / beta2:     0.9 / 0.999
  Adam epsilon:             1e-8
  Fixed training probe:     5,000
  Robustness subset:        2,000

This protocol comprises 36 training runs: two datasets times six models times
three seeds. The saved per-run summaries give the actual selected epochs;
selection uses validation loss rather than test accuracy. Training and
validation are disjoint subsets of the official training files. Primary
holdout testing uses the official 10,000-example test files.

Accuracy fractions are multiplied by 100 for percentages. Accuracy differences
and robustness drops are reported in percentage points. Aggregate tables use
the mean and sample standard deviation across the three training seeds
(ddof=1). These summaries describe initialization and training-order variation
on fixed splits; they are not confidence intervals or significance tests.

Robustness evaluates 12 conditions per model/seed/dataset: a clean reference,
eight translations (four directions at radii one and two), and three Gaussian
noise levels (sigma 0.05, 0.10 and 0.20). The protocol therefore contains 432
clean/perturbed evaluations. Shifts crop outgoing pixels and fill exposed
borders with zeros; noisy pixels are clipped to [0,1]. All models receive the
same perturbed inputs. Each drop is relative to the same 2,000-example subset's
clean score, not the 10,000-example primary-test table. Translation directions
are averaged within each seed before aggregation across seeds.

Additional confirmation excludes the 500 official test indices inspected in
the pilot, leaving 9,500 examples per dataset. The evaluator applies the saved
validation-selected FULL checkpoints without retraining or retuning. This is
a subset of the primary test set; its statistics are dependent on the primary
test statistics. The exclusion specifically addresses exposure to the earlier
pilot examples. Confirmation scores belong to their own saved tables and must
not be substituted for primary-test or robustness scores.

4. VERIFY THE ARCHIVE AND REBUILD THE REPORT

Run all commands in this section from the directory containing main.tex.
The following standard-library check verifies the recorded completion status,
execution-source identity, principal row counts and preservation of executed
code cells. It reads saved records and performs no experiment:

python - <<'PY'
import csv, hashlib, json
from pathlib import Path
nb = json.loads(Path("execution/CNN_JAX_Full_Executed.ipynb").read_text())
meta = nb["metadata"]
assert meta["execution_provenance"]["status"] == "completed"
source = Path("execution/CNN_JAX_Full.py").read_bytes()
assert hashlib.sha256(source).hexdigest() == meta["execution_provenance"]["source_sha256"]
run = Path("evidence/full_run")
confirmation = json.loads((run / "confirmation_protocol.json").read_text())
assert confirmation["status"] == "completed" and confirmation["completed_evaluations"] == 36
for name, expected in [("results_per_seed.csv", 36), ("robustness_per_seed.csv", 432), ("confirmation_per_seed.csv", 36)]:
    with (run / name).open(newline="") as handle:
        assert len(list(csv.DictReader(handle))) == expected, name
cells = [{"cell_number": i + 1, "cell": c} for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code"]
encoded = json.dumps(cells, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()
update = meta["documentation_updated_after_execution"]
assert hashlib.sha256(encoded).hexdigest() == update["code_cells_sha256_before"] == update["code_cells_sha256_after"]
assert confirmation["executed_notebook_sha256"] == update["notebook_sha256_before"]
print("Recorded FULL execution and confirmation are complete; code cells are preserved.")
PY

The notebook's documentation metadata records the later Markdown/runtime-
metadata update separately. Confirmation identifies the notebook version used
at evaluation time; the preserved code-cell hash covers source, execution
counts, outputs and cell metadata in both versions.

Use Python with NumPy, Matplotlib and Pillow to rebuild derived assets:

  python build_full_assets.py --run-dir evidence/full_run
  python make_full_feature_maps.py --source-run evidence/full_run
  python build_confirmation_assets.py --run-dir evidence/full_run \
    --notebook execution/CNN_JAX_Full_Executed.ipynb

The numerical generator requires 36 complete summaries, 540 epoch records,
432 robustness evaluations, 84 robustness summaries, valid checkpoints and
indices, a matching environment, and seven recorded passing correctness
groups. It creates generated/full_metrics.tex/.json, table rows,
figures/full_learning_curves.pdf/.png and both full_*_all_curves.pdf/.png
panels. It validates recorded checks without rerunning those checks, training,
inference or confirmation. The feature builder uses unchanged image crops
from the saved FULL visualizations; it does not reconstruct model predictions.
The confirmation helper rebuilds generated/full_confirmation_rows.tex and
generated/full_runtime.tex from saved confirmation and execution records.

The included generated text and numerical assets are sufficient to compile
the supplied report. Choose one of the following LaTeX workflows:

  tectonic --keep-logs main.tex

Tectonic produces main.pdf. Alternatively, with pdfLaTeX, BibTeX, latexmk and
the packages requested by main.tex installed:

  latexmk -pdf -jobname=COMP6701_Final_Report main.tex

The latexmk command produces COMP6701_Final_Report.pdf. Both workflows resolve
the bibliography and cross-references. Keep all included TeX files, generated/,
figures/, evidence/ and the style file together. Paper rebuilding requires no
dataset downloads or model execution. The explicit evidence-directory flags
above keep these commands independent of the original workspace layout.

For an independent package check, using NumPy and the saved evidence:

  python verify_final_package.py --report-dir .

To also check the supplied PDF's team identities and clickable project links,
install PyMuPDF in the verification environment and run:

  python verify_final_package.py --report-dir . --pdf COMP6701_Final_Report.pdf

Use --pdf main.pdf instead when checking Tectonic's output. The verifier prints
a JSON report, recomputes the reported means and sample standard deviations,
and checks run completeness, confirmation IDs and code provenance. It performs
no model inference, training or file writes. The optional PDF checks do not
replace visual inspection of the rendered pages.

5. REPEAT TRAINING AND CONFIRMATION

Dataset image and label files can be downloaded by the included implementation
when ALLOW_DOWNLOAD=True. It verifies expected MD5 hashes and saves SHA-256
manifests. Existing IDX/GZIP files can instead be provided through
LOCAL_DATA_DIRS. The configured public URLs and filenames are in the Python
source. A local cache has the layout cnn_data/mnist/ and
cnn_data/fashion_mnist/, with the four standard image/label files per dataset.

Recorded FULL runtime:
  Python:             3.12.16
  NumPy:              2.5.5
  JAX:                0.11.1
  Backend / device:   CPU / cpu:0
  Platform:           Linux x86_64

Use evidence/full_run/environment.json and the requirements record for the
remaining package versions and complete recorded platform string. In an
isolated compatible environment, install the recorded packages:

  python -m pip install -r execution/requirements-recorded.txt

Keep MODE="full" and match evidence/full_run/config.json. Save a separate copy
of execution/CNN_JAX_Full_Executed.ipynb and execute its code cells in order in
a compatible Jupyter environment, or run the standalone Python form from the
bundle root:

  MPLBACKEND=Agg python execution/CNN_JAX_Full.py

The implementation chooses a writable base directory for Kaggle, Colab or a
local run. Dataset files are cached under cnn_data/, and outputs are written
to a timestamped cnn_project_runs/full_CONFIGURATION_TIMESTAMP/ directory.
A new run has its own identity even when its configuration ID is unchanged.
Differences in software, backend or devices can change numerical results.
The notebook and standalone Python file contain the experiment entry points;
they require no private source tree or separate execution wrapper. Retain the
new timestamped results alongside the archived evidence when comparing runs.

For the archived checkpoints, provide the original dataset files at cnn_data/
and use the recorded JAX/JAXLIB versions and CPU backend. Check the evaluation
inputs without inference or writes:

  python execution/evaluate_confirmation.py --run-dir evidence/full_run \
    --data-root cnn_data --pilot-evidence-dir evidence/pilot_run \
    --source-script execution/CNN_JAX_Full.py \
    --protocol-file execution/full_protocol.json \
    --executed-notebook execution/CNN_JAX_Full_Executed.ipynb --check-only

For fresh confirmation inference, copy evidence/full_run/ to a separate
folder, set --run-dir to that copy, remove --check-only and add --overwrite.
The overwrite option permits replacement of confirmation files in the copy;
the original archived results remain available for comparison. All other
arguments stay as shown above. The evaluator rejects incomplete training
records and mismatched source, JAX/JAXLIB versions or backend.
Use the explicit arguments shown here; they locate every input inside the
extracted bundle or the supplied dataset cache. Absolute paths appearing in
historical provenance records describe the original execution location and
are not required directories for reproduction.

The evaluator writes confirmation_per_seed.csv, confirmation_summary.csv,
confirmation_paired_per_seed.csv, confirmation_paired_summary.csv,
confirmation_protocol.json, confirmation_evaluation.log,
mnist_confirmation_indices.npz and fashion_mnist_confirmation_indices.npz
inside the selected run directory.

Sampling/evaluation seeds:
  Validation selection:                    2026
  Training selection:                      2027
  Test ordering:                           2028
  Fixed training probe:                    2029
  Robustness subset:                       3107
  Noise sigma 0.05 / 0.10 / 0.20:          3207 / 3208 / 3209
  Visualization examples:                  3162
  Epoch order:              100000 + training_seed * 1000 + epoch

The saved *_split_indices.npz and *_evaluation_indices.npz files identify the
exact subsets. Equal numeric indices in the official training and test files
do not indicate shared images: they are separate source files. The FULL
visualization indices must be read from the FULL records; they differ from
the pilot because the validation subset size changed.

Use results_per_seed.csv and each run's summary.json for primary-test values.
Read history.csv at the selected best_epoch for training-probe and validation
values. Use robustness_per_seed.csv for individual perturbation conditions and
robustness_summary.csv for across-seed summaries. Confirmation results use the
separate confirmation CSVs listed above. A confirmation evaluation does not
select a different checkpoint or change any model parameter.

Recorded training intervals include compilation when required, optimization,
training-probe and validation evaluation, and checkpoint/history writes. They
exclude subsequent testing, robustness and visualization work. Compilation is
reused where possible. These values do not constitute a controlled efficiency
benchmark or a complete accounting of project compute and memory.

6. COLLABORATION

All three members collaborated on the project in Kaggle. Responsibilities were
data preparation and training for Laxmipathiraj; model implementation and
correctness checks for Khadijeh; and evaluation, visualization, results analysis
and presentation of that section for Jaskaran. Literature review, integration
and final review were shared. One team member pushed the final notebook to the
shared GitHub repository.
