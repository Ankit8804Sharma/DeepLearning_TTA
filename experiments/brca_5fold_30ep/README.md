# TTA — TCGA-BRCA Five-Fold 30-Epoch Reproduction

## Experiment status

Completed successfully on December 2, 2026.

All five folds completed 30 training epochs each.
All 150 completed epochs were independently verified
using the saved epoch recovery checkpoints.

## Objective

Reproduce the original TTA multimodal survival
prediction architecture on the TCGA-BRCA cohort
using pathology and transcriptomics representations.

## Hardware and environment

- GPU: NVIDIA GeForce RTX 4060, 8 GB
- Operating environment: Windows with WSL2 Ubuntu
- Python: 3.9.19
- PyTorch: 2.3.1+cu121
- Training framework: PyTorch

Exact environment and dependency specifications
are preserved alongside this document.

## Training configuration

- Number of folds: 5
- Epochs per fold: 30
- Total completed epochs: 150
- Warmup epochs: 15
- Optimizer: AdamW
- Learning rate: 0.0001
- Weight decay: 0.00001
- Batch size: 32
- Pathology bag size: 4096
- Pathology input dimension: 1024
- Shared prototypes: 32
- Fusion: Co-attention
- Survival objective: Cox loss
- Early stopping: Disabled
- Target: dss_survival_days

Per-fold configuration files are the authoritative
record of the actual experimental settings.

## Final test results

| Fold | C-index |
|------|---------|
| 0 | 0.6580756014 |
| 1 | 0.6429587482 |
| 2 | 0.7266490765 |
| 3 | 0.5726872247 |
| 4 | 0.7418126428 |

Mean C-index: 0.6684366587171946

Sample standard deviation: 0.0683687614695779

Population standard deviation: 0.06115087927337784

## Experiment history

The initial 30-epoch experiment was interrupted
before completion and did not have a usable
intermediate recovery checkpoint.

Epoch-level checkpoint saving was subsequently
implemented in TTA/src/training/trainer.py.

Training was restarted and successfully completed
all five folds.

The completed recovery checkpoints preserve the
model, optimizer, scheduler, completed epoch,
selected WSI and omics heads, and saved random
number generator states.

Automatic checkpoint restoration has not yet
been implemented or validated.

## Saved artifacts

Each completed fold contains:

- Final model checkpoint
- Epoch recovery checkpoint
- Experiment configuration
- Training log
- CSV and JSON test summaries
- Training and testing representation dump
- Test prediction file

The all_dumps.h5 files use Python pickle
serialization despite their .h5 extension.

The interrupted experiment configuration and
training log are also preserved.

## Dataset

TCGA-BRCA pathology UNI representations,
prepared transcriptomics data, hallmark signatures,
and five-fold patient splits were used.

Pathology dataset revision:
2ee7a453020c4cf67ec912e21500291488c761c4

The approximately 65 GB external pathology dataset
is not included in ordinary Git version control.

Patient-level data and derived artifacts may only
be redistributed when permitted by applicable
dataset and institutional requirements.

The complete local artifact inventory and checksum
manifest document the original experiment files.

## Scientific limitations

This is an original-duration reproduction using
the available implementation, hardware and data,
not a guaranteed exact replication of every
published experimental setting.

The reproduction includes documented evaluation,
worker configuration and checkpointing changes.

The BRCA cohort has substantial censoring and
relatively few observed survival events.

The 30-epoch experiment did not consistently
outperform the separate 5-epoch experiment.

Differences cannot be attributed solely to training
duration because the experiments also differ in
warmup schedules and execution environments.

## Research extension

No proposed research extension has been
implemented in this baseline experiment.

The original trained TTA models and saved
representations are preserved for subsequent
controlled extension experiments.
