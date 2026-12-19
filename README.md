# COMP 6701: Convolution and Pooling in Small Image Classifiers

## Final FULL experiment

The final results use the completed FULL experiment: six models, two datasets
(MNIST and Fashion-MNIST), three training seeds, and 15 epochs per run.
Each dataset uses 55,000 training examples, 5,000 validation examples, and
10,000 primary test examples. This gives 36 training runs and 540 recorded
epochs. Checkpoints are selected by minimum validation cross-entropy.

**Start with the [executed FULL notebook](execution/CNN_JAX_Full_Executed.ipynb).**
Its code, saved outputs and execution metadata identify the experiment used
for the final report. The [standalone Python source](execution/CNN_JAX_Full.py)
selects `MODE = "full"`.

| Material | Location |
| --- | --- |
| Executed FULL notebook | [Notebook with saved outputs](execution/CNN_JAX_Full_Executed.ipynb) |
| FULL Python implementation | [CNN_JAX_Full.py](execution/CNN_JAX_Full.py) |
| Primary test results, by seed | [results_per_seed.csv](evidence/full_run/results_per_seed.csv) |
| Primary test means and sample SDs | [results_summary.csv](evidence/full_run/results_summary.csv) |
| Robustness results, by seed and perturbation | [robustness_per_seed.csv](evidence/full_run/robustness_per_seed.csv) |
| Robustness summaries | [robustness_summary.csv](evidence/full_run/robustness_summary.csv) |
| Configuration and execution environment | [config.json](evidence/full_run/config.json), [environment.json](evidence/full_run/environment.json) |
| Correctness checks | [correctness_checks.json](evidence/full_run/correctness_checks.json) |
| Confirmation excluding pilot test examples | [confirmation_summary.csv](evidence/full_run/confirmation_summary.csv), [protocol](evidence/full_run/confirmation_protocol.json) |
| Per-run histories and selected checkpoints | [MNIST](evidence/full_run/mnist/), [Fashion-MNIST](evidence/full_run/fashion_mnist/) |
| Project report | [COMP6701_Final_Report.pdf](COMP6701_Final_Report.pdf) |
| Detailed reproduction and report-building instructions | [README.txt](README.txt) |

## Clean test accuracy

Values are percentages, reported as mean +/- sample standard deviation across
seeds 0, 1 and 2. The table is derived from `results_summary.csv`; the CSV stores
accuracy as a fraction. Robustness evaluations use their own fixed
2,000-example subset and are recorded separately.

| Model | MNIST (%) | Fashion-MNIST (%) |
| --- | ---: | ---: |
| MLP | 97.31 +/- 0.07 | 87.44 +/- 0.37 |
| CNN with max pooling | 98.83 +/- 0.13 | 89.14 +/- 0.30 |
| CNN with average pooling | 98.87 +/- 0.06 | 89.59 +/- 0.12 |
| CNN with subsampling | 98.31 +/- 0.15 | 87.72 +/- 0.29 |
| CNN with max pooling and GAP | 96.92 +/- 0.31 | 84.19 +/- 0.49 |
| CNN without pooling and with GAP | 95.36 +/- 0.32 | 81.59 +/- 0.42 |

## Execution identity and reproducibility

- FULL run: `full_37ddbf694e_20261219T064553867690Z`.
- Configuration ID: `37ddbf694e`.
- Recorded execution date: 19 December 2026 (UTC).
- Recorded backend: CPU (`cpu:0`), Python 3.12.16, JAX/JAXlib 0.11.1.
- Package versions: [requirements-recorded.txt](execution/requirements-recorded.txt).
- Run protocol: [full_protocol.json](execution/full_protocol.json).
- Execution log: [full_execution.log](execution/full_execution.log).
- Source comparison: [source_comparison.json](execution/source_comparison.json).

The FULL measurements were produced in the CPU environment recorded above.
The notebook includes all 16 executed code cells and their recorded outputs.
The experiment also records 432 robustness evaluations and 36 additional
checkpoint evaluations on 9,500 test examples per dataset after excluding the
500 test indices inspected in the earlier pilot. The confirmation set is a
subset of the primary test set, so its statistics are dependent on the primary
test statistics.

To inspect the recorded experiment, open the notebook and CSV files linked
above. To repeat training or rebuild the report, follow [README.txt](README.txt).
A fresh execution has a new run identity, and differences in software or
hardware can change numerical results.

## Kaggle development and team collaboration

All three team members collaborated on the project notebook in Kaggle.
One member pushed the shared project notebook to this GitHub repository.
The Kaggle links are included below and in the development notebook.
The final FULL measurements are the CPU execution documented in this
repository; they are separate from the earlier Kaggle pilot measurements.

| Team member | Student ID | Main responsibility |
| --- | --- | --- |
| Laxmipathiraj Venkatasalapathi | 40325509 | Data preparation and training |
| Khadijeh Ezzati | 40295160 | Model implementation and correctness checks |
| Jaskaran Singh | 40351380 | Evaluation, visualizations, results analysis and presentation |

Literature review, integration and final review were shared.

- [Kaggle development notebook](https://www.kaggle.com/code/saraezati/cnn-jax?scriptVersionId=380101859)
- [Earlier Kaggle pilot](https://www.kaggle.com/code/saraezati/cnn-jax?scriptVersionId=360938570)
- [Development notebook retained at the repository root](cnn-jax.ipynb)
- [Development source revision used for the FULL execution](https://github.com/sara84ez/CNN-JAX-COMP-6701/blob/e3d9e3642a677ce1fdbe2ba7e72b7e0d5d0adad0/cnn-jax.ipynb)

The root development notebook selects `MODE = "quick"` by default. Use the
executed FULL notebook linked at the top of this page to inspect the reported
FULL results. Its location under `execution/` preserves its relative links
to the evidence and reproduction instructions.
