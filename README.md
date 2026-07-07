# cfDNAmer

cfDNAmer is a PyTorch foundation model for cell-free DNA sequence and methylation modeling. The codebase is organized into focused modules for model definition, data loading, validation, and training.

## Model Summary

The core model is `AdvancedCfDNAModel`, a Transformer encoder for cfDNA fragments. It combines:

- nucleotide token embeddings for `A/C/G/T/N/PAD/MASK`
- fragment length embeddings
- methylation-position indicator embeddings
- chromosome embeddings
- absolute genomic position sinusoidal embeddings
- rotary self-attention, RMSNorm, and SwiGLU feed-forward blocks
- two prediction heads:
  - methylation prediction head
  - masked nucleotide language-modeling head

## Training Phases

The original training script supports three phases:

1. `phase=1`: masked nucleotide pretraining with random 15% masking.
2. `phase=2`: CpG methylation prediction with binary focal loss.
3. `phase=3`: end-motif prediction by masking 5' and 3' 4-mer termini.

Checkpoints are saved as `latest.pt` and `best.pt`; a new phase can initialize from the previous phase's `best.pt`.

## Repository Layout

```text
cfDNAmer/
  README.md
  pyproject.toml
  requirements.txt
  .gitignore
  src/cfdnamer/
    __init__.py
    config.py
    data.py
    layers.py
    losses.py
    model.py
    train.py
    validation.py
  scripts/
    train.py
  docs/
    model_overview.md
  examples/
    data_record.json
```

## Installation

```bash
pip install -e .
```

For GPU training, install a PyTorch build matching your CUDA version before installing this package.

## Usage

Run the original three-phase training entry point:

```bash
python scripts/train.py --phase 1
python scripts/train.py --phase 2
python scripts/train.py --phase 3
```

The original script currently uses hard-coded server paths:

```text
/root/autodl-tmp/Data/26_4_8
/root/autodl-tmp/checkpoints_26_4_14_phase{phase}
```

If you move the project to a new machine, update these paths in `src/cfdnamer/train.py` or refactor them into CLI arguments.

## JSONL Input Format

Each record is expected to include fields similar to:

```json
{
  "seq": "ACGT...",
  "chrom": "1",
  "pos": 123456,
  "frag_len": 167,
  "meth_pos": [10, 42],
  "meth_val": [1.0, 0.0],
  "meth_cov": [5, 3]
}
```

`meth_cov` is optional; if absent, coverage defaults to `1` for every methylation site.

## Important Notes

- The original single-file script has been split into focused modules for easier reuse and maintenance.
- `torch.compile` is enabled in the training loop and requires PyTorch 2.x.
- Validation ROC plotting requires `scikit-learn` and `matplotlib`.
- The model is large by default: 12 layers, 768 hidden dimension, 12 attention heads.
