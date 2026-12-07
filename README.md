# Semantic Subword Tokenization

Semantic Subword Tokenization (SST) is a history-side tokenization and augmentation method for generative recommendation. It starts from fixed-length semantic IDs, learns reusable semantic subwords, and uses behavior-derived replay examples to enrich training while keeping the prediction target in the original SID space.

![SST method overview](docs/assets/sst_method_overview.png)

[View the original method figure (PDF)](docs/assets/sst_method_overview.pdf)

## Method Overview

A conventional generative recommender represents each item as a fixed sequence of semantic tokens, such as `<a_i><b_j><c_k><d_l>`. SST has two components:

- **Item-level subword tokenization (IST):** identifies recurring semantic substructures in item identifiers and uses them to form a more compact, semantically coherent representation of user histories without changing the prediction space.
- **Behavior-induced co-occurrence augmentation (BCA):** leverages regularities in user behavior to enrich the training signal, strengthening associations between related interests while leaving the evaluation protocol unchanged.


## Main Results

![Main experimental results from the SST paper for TIGER-KM, TIGER-VAE, and LETTER on Beauty, Instruments, and Yelp](docs/assets/sst_main_results.png)

## Experiment Data

For Beauty, Instruments, and Yelp, the fixed-SID inputs are under `data/<Dataset>_LETTER/` for LETTER, `data/<Dataset>_TIGER/` for TIGER-VAE, and `data/<Dataset>_rq_kmeans_d_reassign/` for TIGER-KM.

Each directory contains four files. Replace `<Dataset>` with `Beauty`, `Instruments`, or `Yelp`.

```text
<Dataset>.index.json    # item ID -> fixed-length semantic ID (SID) tokens
<Dataset>.inter.json    # chronological user interaction sequences
<Dataset>.sid2pid.json  # fixed SID -> item candidates for PID evaluation
train_data.json        # backbone-specific corpus for learning IST merge rules
```

The three backbones share the same interaction sequences within each dataset. The IST corpus in each directory excludes each user’s final two interactions. The LETTER configurations use the processed data and fixed SIDs from the [official LETTER project](https://github.com/HonghuiBao2000/LETTER) ([Wang et al., CIKM 2024](https://arxiv.org/abs/2405.07314)). TIGER-VAE and TIGER-KM reuse the LETTER interactions and item metadata and build their own SIDs. See [Dataset and SID construction](docs/dataset-construction.md).

The commands below use Beauty / TIGER-VAE. The split and SST builders also accept the other data directories and corresponding dataset filenames. The bundled training and evaluation YAMLs cover the Beauty / TIGER-VAE example.

## Installation

Install a PyTorch build compatible with the local CUDA environment, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Base: Fixed SID

Generate fixed-SID seq2seq splits in the example data directory:

```bash
python tools/build_seq2seq_sliding_dataset.py \
  --output-dir data/Beauty_TIGER \
  --inter-path data/Beauty_TIGER/Beauty.inter.json \
  --history-index-path data/Beauty_TIGER/Beauty.index.json \
  --target-index-path data/Beauty_TIGER/Beauty.index.json \
  --prefix seq2seq_letter \
  --max-history-items 20
```

This creates `train_seq2seq_letter.json`, `val_seq2seq_letter.json`, and `test_seq2seq_letter.json`, matching `pretrain_config/Beauty_TIGER_seq2seq_t5-rec.yaml`.

```bash
python train_single.py \
  --dataset Beauty_TIGER \
  --model_name seq2seq_t5-rec

python evaluate_single.py \
  --dataset Beauty_TIGER \
  --model_name seq2seq_t5-rec \
  --checkpoint experiment/<RUN_DIR>/best_model \
  --eval_split test \
  --generation_constraint full_trie
```

## SST: IST + Behavior Replay

### 1. Learn and apply semantic subwords

```bash
python tools/build_varlen_sid_index.py \
  --input-dir data/Beauty_TIGER \
  --output-dir data/Beauty_TIGER_varlen \
  --selection-strategy bpe \
  --top-k 128 \
  --min-weighted-freq 20 \
  --min-item-support 10 \
  --overwrite
```

This generates the variable-length index, rewritten training corpus, SID mapping, and `varlen_meta.json` under `data/Beauty_TIGER_varlen/`.

### 2. Build variable-history, fixed-target splits

```bash
python tools/build_seq2seq_sliding_dataset.py \
  --output-dir data/Beauty_TIGER_varlen \
  --inter-path data/Beauty_TIGER/Beauty.inter.json \
  --history-index-path data/Beauty_TIGER_varlen/Beauty.index.json \
  --target-index-path data/Beauty_TIGER/Beauty.index.json \
  --prefix seq2seq_letter_fixed_target \
  --max-history-items 20
```

### 3. Add behavior replay to training only

```bash
python tools/build_prefix_pair_augmentation.py \
  --source-dataset-dir data/Beauty_TIGER \
  --target-train-files data/Beauty_TIGER_varlen/train_seq2seq_letter_fixed_target.json \
  --output-suffix _behseq \
  --augmentation-mode sequence_replay \
  --prefix-tokens 2 \
  --window-size 3 \
  --top-k 256 \
  --min-count 10 \
  --max-augmentations-per-pair 50
```

The final training file is `data/Beauty_TIGER_varlen/train_seq2seq_letter_fixed_target_behseq.json`. Validation and test remain the unaugmented fixed-target splits.

```bash
python train_single.py \
  --dataset Beauty_TIGER_varlen \
  --model_name seq2seq_t5-rec

python evaluate_single.py \
  --dataset Beauty_TIGER_varlen \
  --model_name seq2seq_t5-rec \
  --checkpoint experiment/<RUN_DIR>/best_model \
  --eval_split test \
  --generation_constraint full_trie
```

`pretrain_config/Beauty_TIGER_varlen_seq2seq_t5-rec.yaml` is preconfigured for these generated paths.

## Repository Layout

```text
.
├── data/                 # fixed-SID inputs for the nine experiment combinations
├── docs/
│   ├── assets/           # method figure and main results screenshot
│   └── dataset-construction.md
├── llamarec/             # LlamaRec and slot-based model implementations
├── pretrain_config/      # Beauty / TIGER-VAE example configs
├── quantization/
│   ├── dataset.py        # dataset loading and export
│   ├── embeddings.py     # item text embeddings
│   ├── residual_kmeans.py # TIGER-KM semantic IDs
│   └── tiger.py           # TIGER-VAE tokenizer training and SID export
├── tools/
│   ├── build_seq2seq_sliding_dataset.py
│   ├── build_varlen_sid_index.py
│   └── build_prefix_pair_augmentation.py
├── util/                 # tokenization, collation, runtime, and evaluation
├── train_single.py
└── evaluate_single.py
```
