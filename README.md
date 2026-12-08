
<div align="center">

# Together, Then Apart (TTA)

### Multimodal Survival Prediction on TCGA-BRCA

**Deep Learning Research Reproduction**

**Ankit Sharma · 2026CCS1005**

Indian Institute of Technology Jammu

<br/>

[![Paper](https://img.shields.io/badge/arXiv-2511.18089-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2511.18089)
[![Original Code](https://img.shields.io/badge/Original-TTA-181717?style=for-the-badge&logo=github)](https://github.com/Y-Research-SBU/TTA)
[![Dataset](https://img.shields.io/badge/Dataset-TCGA--BRCA-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/datasets/LIUWJ/Data_TMI)

[![Python](https://img.shields.io/badge/Python-3.9.19-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.1-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Ubuntu](https://img.shields.io/badge/Ubuntu-WSL2-E95420?style=flat-square&logo=ubuntu&logoColor=white)](https://ubuntu.com/)
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

[![Status](https://img.shields.io/badge/Reproduction-Completed-success?style=flat-square)](experiments/brca_5fold_30ep/)
[![Folds](https://img.shields.io/badge/Folds-5%2F5-success?style=flat-square)](experiments/brca_5fold_30ep/results.csv)
[![Epochs](https://img.shields.io/badge/Epochs-150%2F150-success?style=flat-square)](experiments/brca_5fold_30ep/)
[![C-index](https://img.shields.io/badge/Mean_C--index-0.6684-2563EB?style=flat-square)](experiments/brca_5fold_30ep/aggregate_summary.json)

<br/>

**Histopathology · Transcriptomics · Optimal Transport · Contrastive Learning · Survival Analysis**

<br/>

[Overview](#overview) ·
[Architecture](#model-architecture) ·
[Dataset](#dataset) ·
[Results](#experimental-results) ·
[Installation](#installation) ·
[Reproduction](#running-the-experiments) ·
[Citation](#citation)

</div>

---

<div align="center">

## Reproduction at a Glance

<table>
<tr>
<td align="center" width="25%">
<h2>0.6684</h2>
Mean C-index
</td>
<td align="center" width="25%">
<h2>0.0684</h2>
Sample SD
</td>
<td align="center" width="25%">
<h2>5 / 5</h2>
Completed Folds
</td>
<td align="center" width="25%">
<h2>150</h2>
Training Epochs
</td>
</tr>
<tr>
<td align="center">
<h2>868</h2>
Eligible Patients
</td>
<td align="center">
<h2>2,855</h2>
Pathology Feature Files
</td>
<td align="center">
<h2>50</h2>
Hallmark Pathways
</td>
<td align="center">
<h2>32</h2>
Shared Prototypes
</td>
</tr>
</table>

**Completed five-fold experimental reproduction on TCGA-BRCA**

</div>

---

## Overview

This repository presents an academic reproduction of **Together, Then Apart: Balancing Alignment and Distinctiveness for Multimodal Survival Analysis (TTA)** on the TCGA Breast Invasive Carcinoma (TCGA-BRCA) cohort.

The objective is to reproduce, understand and experimentally evaluate the released multimodal deep learning framework using paired histopathology and transcriptomic representations for disease-specific survival prediction.

The original TTA architecture is retained. Our work focuses on dataset preparation, experimental execution, evaluation correctness, training reliability and reproducibility.

> This repository is an independent academic reproduction of the original TTA research. It is not the official repository of the original authors and does not claim a novel model architecture.

### Original Research

**Together, Then Apart: Balancing Alignment and Distinctiveness for Multimodal Survival Analysis**

Wenjing Liu, Qin Ren, Wen Zhang, Yuewei Lin and Chenyu You.

<div align="center">

[![Research Paper](https://img.shields.io/badge/Research_Paper-PDF-B31B1B?style=flat-square&logo=arxiv)](https://arxiv.org/pdf/2511.18089)
[![Project Page](https://img.shields.io/badge/Official-Project_Page-4285F4?style=flat-square)](https://y-research-sbu.github.io/TTA/)
[![Implementation](https://img.shields.io/badge/Official-Implementation-181717?style=flat-square&logo=github)](https://github.com/Y-Research-SBU/TTA)

</div>

---

## Model Architecture

The TTA framework addresses two complementary objectives in multimodal survival analysis:

- **Alignment:** Identify shared prognostic information across histopathology and transcriptomics.
- **Distinctiveness:** Preserve complementary modality-specific information that may be lost through excessive alignment.

<div align="center">

<img src="docs/assets/TTA-method.png" alt="Original Together Then Apart architecture" width="95%"/>

<br/>

<sub>Figure: Original TTA architecture by Liu et al. Retained from the official research repository for reference and attribution.</sub>

</div>

### Computational Pipeline

```mermaid
flowchart TD
    A["Histopathology: UNI Features"] --> C["Pathology Tokens"]
    B["Transcriptomics: Hallmark Pathways"] --> D["Genomic Tokens"]

    C --> E["Together: Shared Prototypes + UOT"]
    D --> E

    E --> F["Apart: Modality Anchors + Self-Attention"]
    F --> G["Co-Attention Fusion"]
    G --> H["Mean Pooling + Concatenation"]
    H --> I["512-D Patient Representation"]
    I --> J["Linear Survival Prediction Head"]
    J --> K["Patient-Level Log-Risk Score"]
```

### Architecture Components

| Stage | Method | Output |
| :--- | :--- | :--- |
| Pathology encoding | Projection of precomputed UNI features | 4,096 × 256 |
| Transcriptomic encoding | Independent pathway encoders | 50 × 256 |
| Together | Shared prototypes and joint UOT | 32 × 256 per modality |
| Apart | Anchor-guided contrastive refinement | 32 × 256 per modality |
| Fusion | Co-attention and mean pooling | 256 per modality |
| Concatenation | Multimodal representation | 512 |
| Prediction | Linear survival head | Scalar log-risk |

<details>
<summary><b>Detailed Architecture Explanation</b></summary>

### 1. Tokenization

Histopathology inputs consist of precomputed 1,024-dimensional UNI patch embeddings. Patient-level bags are limited to 4,096 instances through subsampling or padding and projected into a 256-dimensional embedding space.

Transcriptomic features are grouped into 50 Hallmark pathways. Each pathway is independently encoded into the same embedding dimension.

### 2. Together

Both modalities interact with a common bank of 32 shared prototypes.

Joint unbalanced optimal transport produces soft token-to-prototype assignments, allowing the model to aggregate shared prognostic patterns without enforcing rigid one-to-one correspondence between modalities.

### 3. Apart

Modality-specific anchors and self-attention refine the aligned representations.

Contrastive regularization encourages each modality to retain distinctive information while preserving the shared structure obtained during the Together stage.

### 4. Fusion and Survival Prediction

Co-attention enables interaction between the refined pathology and transcriptomic tokens.

Mean pooling and concatenation generate a 512-dimensional patient representation, which is passed through a linear prediction head to obtain a scalar log-risk score.

The model is trained using the Cox survival objective together with the auxiliary objectives implemented in the released TTA code.

</details>

---

## Dataset

<div align="center">

[![TCGA](https://img.shields.io/badge/Cohort-TCGA--BRCA-2563EB?style=for-the-badge)](https://portal.gdc.cancer.gov/)
[![UNI](https://img.shields.io/badge/Pathology-UNI-7C3AED?style=for-the-badge)](https://github.com/mahmoodlab/UNI)
[![MMP](https://img.shields.io/badge/Data_Resources-MMP-181717?style=for-the-badge)](https://github.com/mahmoodlab/MMP)

</div>

### Histopathology and Transcriptomics

| Property | Specification |
| :--- | :--- |
| Cancer cohort | TCGA Breast Invasive Carcinoma |
| Prediction target | Disease-specific survival |
| Pathology encoder | UNI |
| Pathology feature files | 2,855 |
| Pathology feature dimension | 1,024 |
| Pathology bag size | 4,096 |
| External pathology dataset | Approximately 65 GB |
| Transcriptomic pathways | 50 Hallmark pathways |
| Available signature genes | 4,168 |
| Evaluation protocol | Five predefined patient folds |

### Eligible Patient Cohort

<div align="center">

<table>
<tr>
<td align="center" width="33%">
<h2>868</h2>
Total Patients
</td>
<td align="center" width="33%">
<h2>60</h2>
Observed Events
</td>
<td align="center" width="33%">
<h2>808</h2>
Censored Patients
</td>
</tr>
</table>

**Observed events: 6.9% · Censoring rate: 93.1%**

</div>

The pathology representations were acquired from the released precomputed UNI dataset. The pathology encoder was not trained from scratch.

Transcriptomic features, Hallmark pathway signatures and survival splits follow the data organization used by MMP.

---

## Implementation and Reproduction Work

The reproduction involved the following stages:

| Stage | Work Completed |
| :--- | :--- |
| Literature and architecture study | Analysis of the original TTA methodology and implementation |
| Environment preparation | PyTorch, CUDA and WSL2 configuration |
| Dataset acquisition | Download and verification of pathology representations |
| Data preparation | Matching pathology, transcriptomics and survival labels |
| Preliminary experiments | Smoke testing and initial fold evaluation |
| Training reliability | Stable execution scripts and progress monitoring |
| Evaluation correction | Correction of the Cox evaluation log-risk transformation |
| Checkpointing | Epoch-level recovery checkpoint saving |
| Final experiments | Completion of five folds with 30 epochs each |
| Numerical verification | Independent C-index calculation from saved predictions |
| Reproducibility | Preservation of configurations, environment and experimental artifacts |

<details>
<summary><b>Evaluation Correction</b></summary>

The original evaluation pipeline applied an inappropriate transformation to the predicted Cox log-risk scores when computing the evaluation loss.

The evaluation path was corrected to use the raw predicted log-risk values.

This was an evaluation-only correction. It did not require retraining or change the saved patient risk predictions or their C-index.

Further details are available in the [evaluation audit](experiments/brca_fold0_smoke/EVALUATION_AUDIT.md).

</details>

<details>
<summary><b>Training Reliability and Checkpointing</b></summary>

An initial 30-epoch training attempt was interrupted before completion.

Epoch-level recovery checkpoint saving was subsequently implemented in `TTA/src/training/trainer.py`.

The recovery checkpoints preserve:

- Model state.
- Optimizer state.
- Learning rate scheduler state.
- Completed epoch.
- Selected WSI and omics heads.
- Random number generator states.

The experiments were restarted and all five folds were successfully completed.

Automatic checkpoint restoration has not been implemented or validated.

</details>

These contributions concern experimental reproduction, execution reliability and evaluation correctness. No architectural novelty is claimed.

---

## Training Configuration

| Parameter | Value |
| :--- | :--- |
| Number of folds | 5 |
| Epochs per fold | 30 |
| Total completed epochs | 150 |
| Batch size | 32 |
| Pathology bag size | 4,096 |
| Pathology input dimension | 1,024 |
| Embedding dimension | 256 |
| Shared prototypes | 32 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.00001 |
| Learning rate scheduler | Cosine |
| Learning rate warmup | 15 epochs |
| Survival objective | Cox partial likelihood |
| Fusion mechanism | Co-attention |
| Early stopping | Disabled |

<details>
<summary><b>Additional TTA Configuration</b></summary>

| Configuration | Setting |
| :--- | :--- |
| Modality | Multimodal |
| Shared prototype bank | Enabled |
| Joint optimal transport | Enabled |
| Optimal transport mode | Unbalanced OT |
| Modality refinement | Enabled |
| Prototype pseudo-label supervision | Enabled |
| Modality-anchor contrast | Enabled |
| Histopathology aggregation | Mean pooling |

The exact per-fold configurations are available under:

[`experiments/brca_5fold_30ep/configs/`](experiments/brca_5fold_30ep/configs/)

These archived configuration files are the authoritative record of the actual completed experiment settings.

</details>

---

## Experimental Results

### Five-Fold Evaluation

<div align="center">

| Fold | Training Patients | Test Patients | Test Events | Epochs | Test C-index |
| :---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 692 | 176 | 8 | 30 | 0.6581 |
| 1 | 700 | 168 | 9 | 30 | 0.6430 |
| 2 | 686 | 182 | 20 | 30 | 0.7266 |
| 3 | 702 | 166 | 7 | 30 | 0.5727 |
| 4 | 692 | 176 | 16 | 30 | 0.7418 |

<br/>

### Mean C-index: 0.6684 ± 0.0684

<sub>Arithmetic mean ± sample standard deviation across five folds.</sub>

</div>

### Fold-Level Performance

```text
Fold 0   0.6581   █████████████░░░░░░░
Fold 1   0.6430   █████████████░░░░░░░
Fold 2   0.7266   ███████████████░░░░░
Fold 3   0.5727   ███████████░░░░░░░░░
Fold 4   0.7418   ███████████████░░░░░
──────────────────────────────────────
Mean     0.6684   █████████████░░░░░░░
```

### Comparison with Published Results

| Experiment | Mean C-index | Standard Deviation |
| :--- | ---: | ---: |
| Published TTA — BRCA | 0.7260 | 0.0390 |
| Our reproduction — BRCA | 0.6684 | 0.0684 |
| Absolute difference | −0.0576 | — |

The reproduced results were independently recalculated from the saved test predictions.

The C-index measures the concordance of predicted survival risk rankings, not classification accuracy.

<details>
<summary><b>Full-Precision Experimental Results</b></summary>

| Fold | Test C-index |
| :---: | ---: |
| 0 | 0.6580756013745704 |
| 1 | 0.6429587482219061 |
| 2 | 0.7266490765171504 |
| 3 | 0.5726872246696035 |
| 4 | 0.7418126428027418 |

- Mean C-index: 0.6684366587
- Sample standard deviation: 0.0683687615
- Population standard deviation: 0.0611508793
- Total completed epochs: 150

</details>

<div align="center">

[![Experiment Records](https://img.shields.io/badge/Experiment-Records-2563EB?style=for-the-badge)](experiments/brca_5fold_30ep/)
[![Results](https://img.shields.io/badge/Results-CSV-059669?style=for-the-badge)](experiments/brca_5fold_30ep/results.csv)
[![Summary](https://img.shields.io/badge/Aggregate-JSON-7C3AED?style=for-the-badge)](experiments/brca_5fold_30ep/aggregate_summary.json)

</div>

---

## Hardware and Software

<div align="center">

[![GPU](https://img.shields.io/badge/NVIDIA-RTX_4060-76B900?style=for-the-badge&logo=nvidia&logoColor=white)](https://www.nvidia.com/)
[![VRAM](https://img.shields.io/badge/VRAM-8_GB-76B900?style=for-the-badge)](#hardware-and-software)

</div>

| Component | Configuration |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 4060 |
| GPU memory | 8 GB |
| Operating environment | Windows with WSL2 Ubuntu |
| Python | 3.9.19 |
| PyTorch | 2.3.1+cu121 |
| CUDA runtime used by PyTorch | 12.1 |
| Training framework | PyTorch |

Exact environment specifications:

- [Installed environment](experiments/brca_5fold_30ep/environment.yaml)
- [Python dependencies](experiments/brca_5fold_30ep/requirements.txt)
- [GPU information](experiments/brca_5fold_30ep/gpu_information.txt)
- [PyTorch information](experiments/brca_5fold_30ep/pytorch_information.txt)

---

## Repository Structure

```text
DeepLearning_TTA/
│
├── LICENSE
├── README.md
├── env.yaml
│
├── data/                       # External feature data instructions
├── docs/                       # Original TTA reference website
│
├── experiments/
│   ├── brca_fold0_smoke/        # Initial reproduction and evaluation audit
│   └── brca_5fold_30ep/         # Completed five-fold experiment
│       ├── configs/            # Archived fold configurations
│       ├── results.csv
│       ├── aggregate_summary.json
│       ├── environment.yaml
│       └── requirements.txt
│
└── TTA/
    └── src/
        ├── mil_models/         # TTA architecture
        ├── training/           # Training and evaluation
        ├── utils/              # Loss functions and utilities
        ├── wsi_datasets/       # Multimodal dataset loaders
        ├── scripts/            # Experiment execution scripts
        ├── data_csvs/          # Transcriptomic data
        ├── splits/             # Predefined patient splits
        ├── logs/               # Training logs
        └── results_reproduction/
```

---

## Installation

### 1. Clone the Repository

A Linux or native WSL2 Ubuntu filesystem is recommended.

Some archived experiment directories contain colons in their names. These paths cannot currently be checked out on a standard Windows filesystem.

```bash
git clone https://github.com/Ankit8804Sharma/DeepLearning_TTA.git
cd DeepLearning_TTA
```

### 2. Create the Environment

```bash
conda env create -f env.yaml
conda activate tta
```

The exact installed environment used in the completed experiment is separately preserved in the experiment directory.

### 3. Verify PyTorch and CUDA

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

---

## Data Preparation

### Pathology Features

Download the precomputed TCGA-BRCA UNI features from the original dataset release:

[LIUWJ/Data_TMI](https://huggingface.co/datasets/LIUWJ/Data_TMI)

Dataset revision used in the reproduction:

```text
2ee7a453020c4cf67ec912e21500291488c761c4
```

Expected directory structure:

```text
tcga_brca_uni/
└── extracted_mag20x_patch256_fp/
    └── uni/
        └── feats_h5/
            ├── slide_id_1.h5
            ├── slide_id_2.h5
            └── ...
```

### Transcriptomics and Survival Splits

The RNA profiles, Hallmark signatures and survival splits follow the original MMP data organization.

```text
TTA/src/
├── data_csvs/
│   └── rna/
│       ├── hallmarks/
│       │   └── BRCA/
│       │       └── rna_clean.csv
│       └── metadata/
│           └── hallmarks_signatures.csv
└── splits/
    └── survival/
        ├── TCGA_BRCA_overall_survival_k=0/
        ├── TCGA_BRCA_overall_survival_k=1/
        ├── TCGA_BRCA_overall_survival_k=2/
        ├── TCGA_BRCA_overall_survival_k=3/
        └── TCGA_BRCA_overall_survival_k=4/
```

The approximately 65 GB external pathology feature dataset is not included in the repository.

Data access, usage and redistribution are subject to the applicable dataset and institutional requirements.

---

## Running the Experiments

Configure the local pathology feature root:

```bash
export TTA_DATA_ROOT=/path/to/tcga_brca_uni/
```

Navigate to the source directory:

```bash
cd TTA/src
```

### Complete Five-Fold Experiment

```bash
bash scripts/survival/run_all_brca_folds.sh 30ep 0 4
```

### Single-Fold Experiment

```bash
bash scripts/survival/run_all_brca_folds.sh 30ep 0 0
```

### Shorter Five-Epoch Experiment

```bash
bash scripts/survival/run_all_brca_folds.sh 5ep 0 4
```

The five-epoch experiments and initial smoke tests are separate from the final reported 30-epoch results.

The archived execution scripts may require local environment, GPU and filesystem adjustments before use on a different system.

---

## Reproducibility

The completed experimental records preserve the following:

| Artifact | Purpose |
| :--- | :--- |
| `config.json` | Actual experiment configuration |
| `train.log` | Training progress and recorded metrics |
| `s_checkpoint.pth` | Final trained model weights |
| `recovery_epoch.pth` | Saved epoch-level training state |
| `summary.csv` | Fold-level evaluation results |
| `summary.csv.json` | Structured evaluation summary |
| `test_results.pkl` | Saved test predictions |
| `all_dumps.h5` | Saved training and testing representations |
| `environment.yaml` | Installed software environment |
| `requirements.txt` | Python dependency versions |
| `SHA256SUMS.txt` | Original artifact checksum manifest |

**Serialization note:** Files named `all_dumps.h5` use Python pickle serialization despite their `.h5` extension. Only load trusted serialized artifacts.

Automatic checkpoint restoration has not been implemented or validated.

For detailed experimental documentation, refer to the [five-fold reproduction records](experiments/brca_5fold_30ep/README.md).

---

## Limitations

The reproduction successfully completed the intended five-fold training and evaluation protocol. However, the following limitations remain:

- The mean C-index is lower than the published BRCA benchmark.
- Approximately 93.1% of eligible patients are censored.
- The available RNA data lacks 73 genes from the full Hallmark signature union.
- Early stopping and execution settings differ from the original experiment configuration.
- The individual effects of these discrepancies have not been isolated through controlled experiments.
- Exact numerical replication of the published benchmark has not been achieved.
- No architectural research extension has been implemented or evaluated.

These observations should not be interpreted as proven causal explanations for the performance difference.

---

## Conclusion

The released TTA architecture was successfully implemented and experimentally evaluated across five predefined TCGA-BRCA patient folds.

The completed reproduction consists of 150 training epochs and achieves a mean C-index of **0.6684 ± 0.0684**.

The repository documents the complete reproduction process, implementation-level corrections, experimental results and limitations while retaining the original model architecture.

---

## Citation

If using the original TTA architecture, please cite the original research:

```bibtex
@article{liu2025together,
  title   = {Together, Then Apart: Balancing Alignment
             and Distinctiveness for Multimodal Survival Analysis},
  author  = {Liu, Wenjing and Ren, Qin and Zhang, Wen
             and Lin, Yuewei and You, Chenyu},
  journal = {arXiv preprint arXiv:2511.18089},
  year    = {2025}
}
```

### Research Resources

| Resource | Reference |
| :--- | :--- |
| Original TTA paper | [arXiv:2511.18089](https://arxiv.org/abs/2511.18089) |
| Official TTA implementation | [Y-Research-SBU/TTA](https://github.com/Y-Research-SBU/TTA) |
| Original project website | [TTA Project](https://y-research-sbu.github.io/TTA/) |
| MMP | [mahmoodlab/MMP](https://github.com/mahmoodlab/MMP) |
| UNI | [mahmoodlab/UNI](https://github.com/mahmoodlab/UNI) |
| Pathology features | [LIUWJ/Data_TMI](https://huggingface.co/datasets/LIUWJ/Data_TMI) |
| TCGA | [Genomic Data Commons](https://portal.gdc.cancer.gov/) |

---

## License

The original TTA implementation is distributed under the [MIT License](LICENSE).

**Copyright (c) 2025 Y-Research @SBU**

The original copyright and permission notices are retained.

The software license does not automatically extend to third-party datasets, pretrained representations, figures or patient-level experimental artifacts. Such resources remain subject to their applicable terms.

## Acknowledgements

Full credit for the original TTA architecture and methodology belongs to Wenjing Liu, Qin Ren, Wen Zhang, Yuewei Lin and Chenyu You.

We acknowledge the original TTA research team, TCGA, UNI, MMP and the associated research and data resources used during this academic reproduction.

---

<div align="center">

**Deep Learning · Research Reproduction · IIT Jammu**

Ankit Sharma | 2026CCS1005

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-DeepLearning__TTA-181717?style=for-the-badge&logo=github)](https://github.com/Ankit8804Sharma/DeepLearning_TTA)

<sub>Academic reproduction of Together, Then Apart (TTA).</sub>

<sub>Original architecture and methodology credited to their respective authors.</sub>

</div>
