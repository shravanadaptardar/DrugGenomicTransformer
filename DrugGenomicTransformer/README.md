# DrugGenomicTransformer

A multi-modal deep learning model for predicting cancer drug response by jointly encoding drug chemical structure (SMILES), gene expression profiles, and somatic mutation data.

---

## Overview

**DrugGenomicTransformer (DGT)** predicts how sensitive a cancer cell line is to a given drug. It outputs two targets simultaneously:

- **LN_IC50** — log-transformed drug concentration for 50% inhibition (potency)
- **AUC** — area under the dose-response curve (efficacy)

The model fuses three independent data streams through a four-stage architecture:

```
SMILES ──► Drug Transformer Encoder (4-layer Pre-LN)
                                                    ├──► Cross-Modal Attention ──► Fusion MLP ──► IC50 / AUC
Expression ──► Residual MLP ──► Gated GLU Fusion ──┘
Mutations  ──► Residual MLP ──┘
```

---

## Architecture

| Stage | Module | Input → Output |
|---|---|---|
| 1a | Drug Transformer Encoder | SMILES tokens → CLS (128) + seq (L×128) |
| 1b | Expression Encoder (Residual MLP) | 1024 genes → 256 |
| 1c | Mutation Encoder (Residual MLP) | 512 genes → 256 |
| 2  | Gated Genomic Fusion (GLU) | expr(256) + mut(256) → genomic(256) |
| 3  | Cross-Modal Attention (2-path) | genomic + drug_seq → cross vectors (128+128) |
| 4  | Fusion MLP | 640 → 320 → 160 → IC50, AUC |

**Loss:** Uncertainty-weighted multi-task loss with learnable log-variance parameters (Kendall et al., 2018) that automatically balance the two regression targets.

---

## Data Requirements

You need **5 files** placed in a `./data/` directory. All are publicly available:

| File (pattern) | Source | Description |
|---|---|---|
| `OmicsExpressionProteinCodingGenesTPMLogp1.csv` | [DepMap Portal](https://depmap.org/portal/download/) | Gene expression (TPM, log1p) |
| `Model.csv` | [DepMap Portal](https://depmap.org/portal/download/) | Cell line metadata + lineage |
| `GDSC2_fitted_dose_response_*.csv` | [GDSC](https://www.cancerrxgene.org/downloads/bulk_download) | Drug sensitivity (IC50, AUC) |
| `GDSC_DrugAnnotation.csv` | [GDSC](https://www.cancerrxgene.org/downloads/bulk_download) | Drug names + canonical SMILES |
| `OmicsSomaticMutations*.maf` | [DepMap Portal](https://depmap.org/portal/download/) | Somatic mutation calls (optional) |

> **Note:** The mutation file is optional. If missing, the mutation encoder defaults to zero vectors and training proceeds normally.

---

## Installation

```bash
git clone https://github.com/shravanadaptardar/DrugGenomicTransformer.git
cd DrugGenomicTransformer
pip install -r requirements.txt
```

### Requirements

- Python ≥ 3.8
- PyTorch ≥ 1.12 (with CUDA for GPU training)
- See `requirements.txt` for full list

---

## Usage

```bash
# Place your data files in ./data/
mkdir data
# ... copy your files here ...

# Run training
python DrugGenomicTransformer.py
```

All outputs (model checkpoint, plots, logs) are saved to `./outputs/`.

### Configuration

All hyperparameters are in the `Config` class at the top of `DrugGenomicTransformer.py`:

```python
class Config:
    DATA_DIR   = "./data"       # path to input data
    OUTPUT_DIR = "./outputs"    # path for outputs
    TOP_GENES  = 1024           # most variable genes retained
    TOP_MUT_GENES = 512         # most frequently mutated genes
    EPOCHS     = 150
    BATCH_SIZE = 256
    LR         = 3e-4
    # ... see file for full list
```

---

## Outputs

After training, `./outputs/` will contain:

| File | Description |
|---|---|
| `dgt_best.pt` | Best model checkpoint (weights + metadata) |
| `01_training.png` | Loss, Pearson r, and log-variance curves over epochs |
| `02_scatter_ic50.png` | Predicted vs. true LN_IC50 scatter plot |
| `03_scatter_auc.png` | Predicted vs. true AUC scatter plot |
| `04_uncertainty.png` | MC-Dropout uncertainty calibration |
| `05_gate_distribution.png` | GLU gate value distribution (expression vs. mutation balance) |
| `06_attn_<drug>.png` | Per-position genomic→drug attention weights |

### Final Results Table (example)

```
╔════════════════════════════════════════════════════════════════════════╗
║             FINAL TEST RESULTS — DrugGenomicTransformer                ║
╠════════════════════════════════════════════════════════════════════════╣
║  Metric              DGT (IC50)   DGT (AUC)    Ridge       RF         ║
╠────────────────────────────────────────────────────────────────────────╣
║  pearson             0.XXXX       0.XXXX       0.XXXX    0.XXXX       ║
║  spearman            0.XXXX       0.XXXX       0.XXXX    0.XXXX       ║
║  rmse                0.XXXX       0.XXXX       0.XXXX    0.XXXX       ║
║  r2                  0.XXXX       0.XXXX       0.XXXX    0.XXXX       ║
╚════════════════════════════════════════════════════════════════════════╝
```

---

## Key Design Choices

**Chemical-Aware SMILES Tokenization**
Regex-based tokenizer treats multi-character atoms (`Br`, `Cl`, `[NH2+]`, `[C@@H]`) as single tokens — preserving chemical semantics that character-level tokenization would destroy.

**Gated Genomic Fusion (GLU)**
A learned sigmoid gate dynamically weights expression vs. mutation contribution per sample. Cell lines with many functional mutations route more signal through the mutation encoder.

**Dual-Path Cross-Modal Attention**
- *Path A*: genomic context attends over the drug token sequence — "which chemical substructures matter for this cell?"
- *Path B*: drug CLS conditioned on genomics attends over the drug sequence — "given this genomic profile, which parts of the drug are relevant?"

**Cell-Line-Disjoint Splits**
Train/val/test splits are made at the cell line level (not sample level), preventing data leakage from the same cell line appearing in multiple splits.

**MC-Dropout Uncertainty**
30 stochastic forward passes with dropout active provide per-prediction uncertainty estimates, useful for flagging low-confidence predictions.

---

## Citation

If you use this code in your research, please cite:

```bibtex
@software{druggenomictransformer,
  title  = {DrugGenomicTransformer: Multi-Modal Drug Response Prediction},
  year   = {2024},
  url    = {https://github.com/shravanadaptardar/DrugGenomicTransformer}
}
```

Uncertainty-weighted multi-task loss based on:
> Kendall, A., Gal, Y., & Cipolla, R. (2018). Multi-task learning using uncertainty to weigh losses for scene geometry and semantics. *CVPR 2018*.

---

## License

MIT License — see [LICENSE](LICENSE) for details.
