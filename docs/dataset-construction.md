# Dataset and SID construction

See [Experiment Data](../README.md#experiment-data) for the fixed-SID directory names. The steps below rebuild the TIGER-VAE and TIGER-KM inputs from the processed LETTER data.

## Source data

- Beauty and Instruments come from [Amazon Review Data (2018)](https://nijianmo.github.io/amazon/index.html).
- Yelp comes from the [Yelp Open Dataset](https://www.yelp.com/dataset).
- The LETTER configurations reuse the processed interactions and fixed SIDs released by the official LETTER project for all three datasets. The LETTER paper does not specify the exact T5 checkpoint used for those SIDs. [LETTER repository](https://github.com/HonghuiBao2000/LETTER) · [LETTER paper](https://arxiv.org/abs/2405.07314)

The paper uses 5-core filtering, chronological ordering within each user’s history, and a maximum history length of 20 for recommender inputs. The builders below start with the processed LETTER `<Dataset>.inter.json` and `<Dataset>.item.json`. Use a matching pair with contiguous item IDs starting at 0. An item ID also identifies its row in the embedding matrix.

For all three datasets, the [seq2seq split builder](../README.md#base-fixed-sid) creates the recommender’s training, validation, and test files from the interaction sequences and SID index. It uses the second-to-last interaction for validation, the last for testing, and the earlier interactions for training.

## Item embeddings

The released TIGER-VAE (RQ-VAE) and TIGER-KM (RQ-KMeans) SIDs use item embeddings from the `google/flan-t5-xl` encoder. For each of Beauty, Instruments, and Yelp, both quantizers use the same precomputed embedding matrix. The embedding pipeline encodes the item title and description with a 128-token cap per field.

Run from the repository root with Python 3.10 or later and the [project dependencies](../requirements.txt). Set `dataset` to `Beauty`, `Instruments`, or `Yelp`. After creating the scratch directory, place the processed interaction and item metadata JSONs in `source_dir`.

```bash
export dataset=Beauty
export build_dir="$(mktemp -d)"
export source_dir="$build_dir/${dataset}_LETTER"
export embedding_path="$build_dir/${dataset}.emb.npy"
export device=cuda:0
mkdir -p "$source_dir"
```

If you have the original embedding matrix, point `embedding_path` to it and skip this step.

```bash
export encoder=google/flan-t5-xl
python - <<'PY'
import os
import numpy as np
from quantization.dataset import infer_dataset_info
from quantization.embeddings import generate_embeddings

source = infer_dataset_info(os.environ["source_dir"])
embeddings = generate_embeddings(
    item_path=source.item_path,
    model_name_or_path=os.environ["encoder"],
    device=os.environ["device"],
    max_length=128,
    text_fields=("title", "description"),
)
np.save(os.environ["embedding_path"], embeddings)
PY
```

## TIGER-VAE

The [TIGER tokenizer](../quantization/tiger.py) trains three quantization layers of 256 codewords each, with a latent dimension of 32 and hidden dimensions of 512, 256, and 128. Export adds a fourth token to distinguish items with the same three quantized codes.

```bash
python -m quantization.tiger train \
  --dataset-dir "$source_dir" \
  --embedding-path "$embedding_path" \
  --output-path "$build_dir/tiger-rqvae.pt" \
  --device "$device" \
  --save-final-only

python -m quantization.tiger build-dataset \
  --dataset-dir "$source_dir" \
  --embedding-path "$embedding_path" \
  --checkpoint "$build_dir/tiger-rqvae.pt" \
  --device "$device"
```

The exporter writes `<Dataset>_TIGER` in the scratch directory. Use the bundled JSONs for the paper’s exact SIDs.

## TIGER-KM

The [residual K-means tokenizer](../quantization/residual_kmeans.py) uses four quantization layers of 256 codewords each and normalizes residuals between layers. It resolves SID collisions by reassigning the final code.

```bash
python - <<'PY'
import os
from quantization.dataset import (
    infer_dataset_info,
    make_output_dataset_dir,
    prepare_output_dataset_dir,
    write_processed_dataset,
)
from quantization.io import code_to_tokens, load_embedding_matrix
from quantization.residual_kmeans import ResidualKMeansConfig, ResidualKMeansTokenizer

source = infer_dataset_info(os.environ["source_dir"])
embeddings = load_embedding_matrix(os.environ["embedding_path"])
config = ResidualKMeansConfig(
    num_hierarchies=4,
    codebook_size=256,
    conflict_repair="final_layer_reassign",
)
codes = ResidualKMeansTokenizer(config).fit_predict(embeddings)
output_dir = make_output_dataset_dir(source.dataset_dir, "rq_kmeans_d_reassign", source.dataset_name)
prepare_output_dataset_dir(source, output_dir)
write_processed_dataset(
    source,
    output_dir,
    {str(item_id): code_to_tokens(code) for item_id, code in enumerate(codes)},
)
PY
```

The exporter writes `<Dataset>_rq_kmeans_d_reassign` in the scratch directory. Use the bundled JSONs for the paper’s exact SIDs.
