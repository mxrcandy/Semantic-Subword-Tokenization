"""Train and export TIGER RQ-VAE semantic IDs."""

import argparse
import json
import os
from dataclasses import asdict, dataclass
from enum import Enum
from typing import List, NamedTuple, Tuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .dataset import (
    DatasetInfo,
    infer_dataset_info,
    make_output_dataset_dir,
    prepare_output_dataset_dir,
    save_json,
    write_processed_dataset,
)
from .io import load_embedding_matrix


def l2norm(x: Tensor, dim: int = -1, eps: float = 1e-12) -> Tensor:
    return F.normalize(x, p=2, dim=dim, eps=eps)


class L2NormalizationLayer(nn.Module):
    def __init__(self, dim: int = -1, eps: float = 1e-12) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return l2norm(x, dim=self.dim, eps=self.eps)


def sample_gumbel(shape: Tuple[int, ...], device: torch.device, eps: float = 1e-20) -> Tensor:
    uniform = torch.rand(shape, device=device)
    return -torch.log(-torch.log(uniform + eps) + eps)


def gumbel_softmax_sample(logits: Tensor, temperature: float, device: torch.device) -> Tensor:
    noisy_logits = logits + sample_gumbel(logits.shape, device=device)
    return F.softmax(noisy_logits / temperature, dim=-1)


class KMeansOutput(NamedTuple):
    centroids: torch.Tensor
    assignment: torch.Tensor


class KMeans:
    def __init__(self, k: int, max_iters: int | None = None, stop_threshold: float = 1e-10) -> None:
        self.k = k
        self.max_iters = max_iters
        self.stop_threshold = stop_threshold
        self.centroids: torch.Tensor | None = None
        self.assignment: torch.Tensor | None = None

    def _init_centroids(self, x: torch.Tensor) -> None:
        batch_size, _ = x.shape
        init_idx = np.random.choice(batch_size, self.k, replace=False)
        self.centroids = x[init_idx, :]
        self.assignment = None

    def _update_centroids(self, x: torch.Tensor) -> None:
        assert self.centroids is not None
        squared_pw_dist = (x.unsqueeze(1) - self.centroids.unsqueeze(0)) ** 2
        centroid_idx = squared_pw_dist.sum(dim=2).min(dim=1).indices
        assigned = torch.arange(self.k, device=x.device).unsqueeze(1) == centroid_idx

        for cluster in range(self.k):
            is_assigned = assigned[cluster]
            if not is_assigned.any():
                rand_idx = torch.randint(0, x.size(0), (1,), device=x.device)
                self.centroids[cluster, :] = x[rand_idx].squeeze(0)
            else:
                self.centroids[cluster, :] = x[is_assigned, :].mean(dim=0)
        self.assignment = centroid_idx

    def run(self, x: torch.Tensor) -> KMeansOutput:
        self._init_centroids(x)
        assert self.centroids is not None

        iteration = 0
        while self.max_iters is None or iteration < self.max_iters:
            old_centroids = self.centroids.clone()
            self._update_centroids(x)
            if torch.norm(self.centroids - old_centroids, dim=1).max() < self.stop_threshold:
                break
            iteration += 1

        assert self.assignment is not None
        return KMeansOutput(centroids=self.centroids, assignment=self.assignment)


def kmeans_init_(tensor: torch.Tensor, x: torch.Tensor) -> None:
    assert tensor.dim() == 2 and x.dim() == 2
    with torch.no_grad():
        output = KMeans(k=tensor.size(0)).run(x)
        tensor.data.copy_(output.centroids)


class ReconstructionLoss(nn.Module):
    def forward(self, x_hat: Tensor, x: Tensor) -> Tensor:
        return ((x_hat - x) ** 2).sum(dim=-1)


class QuantizeLoss(nn.Module):
    def __init__(self, commitment_weight: float = 1.0) -> None:
        super().__init__()
        self.commitment_weight = commitment_weight

    def forward(self, query: Tensor, value: Tensor) -> Tensor:
        emb_loss = ((query.detach() - value) ** 2).sum(dim=-1)
        query_loss = ((query - value.detach()) ** 2).sum(dim=-1)
        return emb_loss + self.commitment_weight * query_loss


class MLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        out_dim: int,
        dropout: float = 0.0,
        normalize: bool = False,
    ) -> None:
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [out_dim]

        layers: list[nn.Module] = []
        for idx, (in_dim, out_dim_i) in enumerate(zip(dims[:-1], dims[1:])):
            layers.append(nn.Linear(in_dim, out_dim_i, bias=False))
            if idx != len(dims) - 2:
                layers.append(nn.SiLU())
                if dropout != 0:
                    layers.append(nn.Dropout(dropout))
        if normalize:
            layers.append(L2NormalizationLayer())
        self.mlp = nn.Sequential(*layers)
        self.input_dim = input_dim

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.input_dim:
            raise ValueError(f"Invalid input dim: expected {self.input_dim}, found {x.shape[-1]}")
        return self.mlp(x)


class QuantizeForwardMode(str, Enum):
    GUMBEL_SOFTMAX = "gumbel_softmax"
    STE = "ste"
    ROTATION_TRICK = "rotation_trick"


class QuantizeDistance(str, Enum):
    L2 = "l2"
    COSINE = "cosine"


class QuantizeOutput(NamedTuple):
    embeddings: Tensor
    ids: Tensor
    loss: Tensor


def efficient_rotation_trick_transform(u: Tensor, q: Tensor, e: Tensor) -> Tensor:
    e = e.unsqueeze(1)
    w = F.normalize(u + q, p=2, dim=1, eps=1e-6).detach()
    return (
        e
        - 2 * (e @ w.unsqueeze(2) @ w.unsqueeze(1))
        + 2 * (e @ u.unsqueeze(2).detach() @ q.unsqueeze(1).detach())
    ).squeeze()


class Quantize(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        n_embed: int,
        do_kmeans_init: bool = True,
        codebook_normalize: bool = False,
        sim_vq: bool = False,
        commitment_weight: float = 0.25,
        forward_mode: QuantizeForwardMode = QuantizeForwardMode.ROTATION_TRICK,
        distance_mode: QuantizeDistance = QuantizeDistance.L2,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_embed = n_embed
        self.embedding = nn.Embedding(n_embed, embed_dim)
        self.forward_mode = QuantizeForwardMode(forward_mode)
        self.distance_mode = QuantizeDistance(distance_mode)
        self.do_kmeans_init = do_kmeans_init
        self.kmeans_initted = False

        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False) if sim_vq else nn.Identity(),
            L2NormalizationLayer(dim=-1) if codebook_normalize else nn.Identity(),
        )
        self.quantize_loss = QuantizeLoss(commitment_weight)
        self._init_weights()

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def _init_weights(self) -> None:
        nn.init.uniform_(self.embedding.weight)

    @torch.no_grad
    def _kmeans_init(self, x: Tensor) -> None:
        kmeans_init_(self.embedding.weight, x=x)
        self.kmeans_initted = True

    def get_item_embeddings(self, item_ids: Tensor) -> Tensor:
        return self.out_proj(self.embedding(item_ids))

    def forward(self, x: Tensor, temperature: float) -> QuantizeOutput:
        if x.shape[-1] != self.embed_dim:
            raise ValueError(f"Expected embed_dim={self.embed_dim}, got {x.shape[-1]}")

        if self.do_kmeans_init and not self.kmeans_initted:
            self._kmeans_init(x)

        codebook = self.out_proj(self.embedding.weight)
        if self.distance_mode == QuantizeDistance.L2:
            dist = (
                (x**2).sum(dim=1, keepdim=True)
                + (codebook.T**2).sum(dim=0, keepdim=True)
                - 2 * x @ codebook.T
            )
        else:
            dist = -(
                x / x.norm(dim=1, keepdim=True) @ (codebook.T) / codebook.T.norm(dim=0, keepdim=True)
            )

        _, ids = dist.detach().min(dim=1)

        if self.training:
            if self.forward_mode == QuantizeForwardMode.GUMBEL_SOFTMAX:
                weights = gumbel_softmax_sample(-dist, temperature=temperature, device=self.device)
                emb = weights @ codebook
                emb_out = emb
            elif self.forward_mode == QuantizeForwardMode.STE:
                emb = self.get_item_embeddings(ids)
                emb_out = x + (emb - x).detach()
            else:
                emb = self.get_item_embeddings(ids)
                emb_out = efficient_rotation_trick_transform(
                    x / (x.norm(dim=-1, keepdim=True) + 1e-8),
                    emb / (emb.norm(dim=-1, keepdim=True) + 1e-8),
                    x,
                )
                emb_out = emb_out * (
                    torch.norm(emb, dim=1, keepdim=True) / (torch.norm(x, dim=1, keepdim=True) + 1e-6)
                ).detach()
            loss = self.quantize_loss(query=x, value=emb)
        else:
            emb_out = self.get_item_embeddings(ids)
            loss = self.quantize_loss(query=x, value=emb_out)

        return QuantizeOutput(embeddings=emb_out, ids=ids, loss=loss)


class RqVaeOutput(NamedTuple):
    embeddings: Tensor
    residuals: Tensor
    sem_ids: Tensor
    quantize_loss: Tensor


class RqVaeComputedLosses(NamedTuple):
    loss: Tensor
    reconstruction_loss: Tensor
    rqvae_loss: Tensor
    embs_norm: Tensor
    p_unique_ids: Tensor


@dataclass
class RqVaeConfig:
    input_dim: int
    embed_dim: int = 32
    hidden_dims: List[int] | None = None
    codebook_size: int = 256
    codebook_kmeans_init: bool = True
    codebook_normalize: bool = False
    codebook_sim_vq: bool = False
    codebook_mode: str = QuantizeForwardMode.ROTATION_TRICK.value
    n_layers: int = 3
    commitment_weight: float = 0.25

    def __post_init__(self):
        if self.hidden_dims is None:
            self.hidden_dims = [512, 256, 128]


class RqVae(nn.Module):
    def __init__(self, config: RqVaeConfig) -> None:
        super().__init__()
        self.config = config
        self.input_dim = config.input_dim
        self.embed_dim = config.embed_dim
        self.hidden_dims = list(config.hidden_dims)
        self.n_layers = config.n_layers
        self.codebook_size = config.codebook_size
        self.commitment_weight = config.commitment_weight

        self.layers = nn.ModuleList(
            [
                Quantize(
                    embed_dim=self.embed_dim,
                    n_embed=self.codebook_size,
                    do_kmeans_init=config.codebook_kmeans_init,
                    codebook_normalize=(idx == 0 and config.codebook_normalize),
                    sim_vq=config.codebook_sim_vq,
                    commitment_weight=self.commitment_weight,
                    forward_mode=config.codebook_mode,
                )
                for idx in range(self.n_layers)
            ]
        )

        self.encoder = MLP(
            input_dim=self.input_dim,
            hidden_dims=self.hidden_dims,
            out_dim=self.embed_dim,
            normalize=config.codebook_normalize,
        )
        self.decoder = MLP(
            input_dim=self.embed_dim,
            hidden_dims=self.hidden_dims[-1::-1],
            out_dim=self.input_dim,
            normalize=True,
        )
        self.reconstruction_loss = ReconstructionLoss()

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    def load_checkpoint(self, path: str) -> dict:
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(state["model"])
        return state

    def encode(self, x: Tensor) -> Tensor:
        return self.encoder(x)

    def decode(self, x: Tensor) -> Tensor:
        return self.decoder(x)

    def get_semantic_ids(self, x: Tensor, gumbel_t: float = 0.001) -> RqVaeOutput:
        res = self.encode(x)
        quantize_loss = 0
        embs, residuals, sem_ids = [], [], []

        for layer in self.layers:
            residuals.append(res)
            quantized = layer(res, temperature=gumbel_t)
            quantize_loss = quantize_loss + quantized.loss
            emb, ids = quantized.embeddings, quantized.ids
            res = res - emb
            sem_ids.append(ids)
            embs.append(emb)

        return RqVaeOutput(
            embeddings=torch.stack(embs, dim=1),
            residuals=torch.stack(residuals, dim=1),
            sem_ids=torch.stack(sem_ids, dim=1),
            quantize_loss=quantize_loss,
        )

    def forward(self, x: Tensor, gumbel_t: float = 0.2) -> RqVaeComputedLosses:
        quantized = self.get_semantic_ids(x, gumbel_t=gumbel_t)
        embs, sem_ids = quantized.embeddings, quantized.sem_ids
        x_hat = self.decode(embs.sum(dim=1))
        x_hat = l2norm(x_hat)

        reconstruction_loss = self.reconstruction_loss(x_hat, x)
        rqvae_loss = quantized.quantize_loss
        loss = (reconstruction_loss + rqvae_loss).mean()

        with torch.no_grad():
            embs_norm = embs.norm(dim=-1)
            matches = (
                sem_ids.unsqueeze(1) == sem_ids.unsqueeze(0)
            ).all(dim=-1)
            p_unique_ids = (~torch.triu(matches, diagonal=1)).all(dim=1).sum() / sem_ids.shape[0]

        return RqVaeComputedLosses(
            loss=loss,
            reconstruction_loss=reconstruction_loss.mean(),
            rqvae_loss=rqvae_loss.mean(),
            embs_norm=embs_norm,
            p_unique_ids=p_unique_ids,
        )


@dataclass
class SemanticIdResult:
    sem_ids: Tensor
    codebook_size: int
    sem_ids_dim: int


class SemanticIdTokenizer:
    def __init__(self, rqvae: RqVae) -> None:
        self.rqvae = rqvae
        self.cached_ids: Tensor | None = None

    def reset(self) -> None:
        self.cached_ids = None

    @property
    def sem_ids_dim(self) -> int:
        return self.rqvae.n_layers + 1

    @property
    def codebook_size(self) -> int:
        return self.rqvae.codebook_size

    def _get_hits(self, query: Tensor, key: Tensor) -> Tensor:
        return (key.unsqueeze(0) == query.unsqueeze(1)).all(dim=-1)

    @torch.no_grad()
    def precompute_corpus_ids(self, embeddings: Tensor, batch_size: int = 512) -> Tensor:
        cached_ids = None
        dedup_dim = []

        for start in range(0, embeddings.size(0), batch_size):
            batch = embeddings[start : start + batch_size].to(self.rqvae.device)
            batch_ids = self.rqvae.get_semantic_ids(batch).sem_ids.detach().cpu()

            is_hit = self._get_hits(batch_ids, batch_ids)
            hits = torch.tril(is_hit, diagonal=-1).sum(dim=-1)

            if cached_ids is None:
                cached_ids = batch_ids.clone()
            else:
                is_hit = self._get_hits(batch_ids, cached_ids)
                hits = hits + is_hit.sum(dim=-1)
                cached_ids = torch.cat([cached_ids, batch_ids], dim=0)
            dedup_dim.append(hits)

        assert cached_ids is not None
        dedup_tensor = torch.cat(dedup_dim, dim=0).unsqueeze(-1)
        self.cached_ids = torch.cat([cached_ids, dedup_tensor], dim=-1)
        return self.cached_ids

    def export_item_tokens(self, embeddings: Tensor, batch_size: int = 512) -> dict[str, list[str]]:
        corpus_ids = self.precompute_corpus_ids(embeddings=embeddings, batch_size=batch_size)
        item_to_tokens = {}
        for item_id, row in enumerate(corpus_ids.tolist()):
            tokens = []
            for level, code in enumerate(row):
                prefix = chr(ord("a") + level)
                tokens.append(f"<{prefix}_{int(code)}>")
            item_to_tokens[str(item_id)] = tokens
        return item_to_tokens


def _dataset_root_name(name: str) -> str:
    base = os.path.basename(os.path.realpath(name).rstrip(os.sep))
    return base.split("_")[0]


def _load_json_if_exists(path: str):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _embedding_meta_matches(meta: dict, dataset_info: DatasetInfo, embedding_path: str | None) -> bool:
    if not meta:
        return False
    meta_dataset_name = meta.get("dataset_name", "")
    if _dataset_root_name(meta_dataset_name) != _dataset_root_name(dataset_info.dataset_name):
        return False
    if embedding_path is None:
        return True
    return os.path.realpath(meta.get("embedding_path", "")) == os.path.realpath(embedding_path)


def find_reusable_embedding(dataset_info: DatasetInfo, explicit_embedding_path: str | None = None) -> str:
    if explicit_embedding_path:
        return os.path.abspath(explicit_embedding_path)

    parent_dir = os.path.dirname(dataset_info.dataset_dir)
    emb_filename = f"{dataset_info.dataset_name}.emb.npy"
    dataset_root = _dataset_root_name(dataset_info.dataset_dir)

    candidates = []
    for sibling in sorted(os.listdir(parent_dir)):
        sibling_dir = os.path.join(parent_dir, sibling)
        if not os.path.isdir(sibling_dir):
            continue
        if _dataset_root_name(sibling_dir) != dataset_root:
            continue
        candidates.append(
            (
                os.path.join(sibling_dir, emb_filename),
                os.path.join(sibling_dir, "quantization_meta.json"),
            )
        )

    for emb_path, meta_path in candidates:
        if not os.path.exists(emb_path):
            continue
        meta = _load_json_if_exists(meta_path)
        if _embedding_meta_matches(meta, dataset_info, explicit_embedding_path):
            return emb_path

    for emb_path, _ in candidates:
        if os.path.exists(emb_path):
            return emb_path

    raise FileNotFoundError(
        f"Could not find a reusable embedding file for {dataset_info.dataset_name}. "
        f"Pass --embedding-path explicitly."
    )


def prepare_tiger_output(dataset_dir: str) -> tuple[DatasetInfo, str]:
    dataset_info = infer_dataset_info(dataset_dir)
    output_dir = make_output_dataset_dir(dataset_info.dataset_dir, "TIGER", dataset_info.dataset_name)
    prepare_output_dataset_dir(dataset_info=dataset_info, output_dir=output_dir)
    return dataset_info, output_dir


def deterministic_train_eval_split(num_items: int, train_ratio: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(num_items)
    train_size = max(1, int(num_items * train_ratio))
    train_idx = np.sort(perm[:train_size])
    eval_idx = np.sort(perm[train_size:])
    if eval_idx.size == 0:
        eval_idx = train_idx[: min(len(train_idx), 1)]
    return train_idx, eval_idx


def save_tiger_dataset(
    dataset_info: DatasetInfo,
    output_dir: str,
    embeddings: np.ndarray,
    item_to_tokens: dict[str, list[str]],
    meta: dict,
) -> None:
    np.save(os.path.join(output_dir, f"{dataset_info.dataset_name}.emb.npy"), embeddings)
    write_processed_dataset(dataset_info=dataset_info, output_dir=output_dir, item_to_tokens=item_to_tokens)
    save_json(meta, os.path.join(output_dir, "quantization_meta.json"))


def add_train_arguments(parser):
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--embedding-path", default=None)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=400000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--gradient-accumulate-every", type=int, default=1)
    parser.add_argument("--eval-every", type=int, default=5000)
    parser.add_argument("--save-every", type=int, default=5000)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--train-ratio", type=float, default=0.95)
    parser.add_argument("--embed-dim", type=int, default=32)
    parser.add_argument("--hidden-dims", nargs="+", type=int, default=[512, 256, 128])
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--commitment-weight", type=float, default=0.25)
    parser.add_argument("--codebook-mode", default="rotation_trick", choices=["gumbel_softmax", "ste", "rotation_trick"])
    parser.add_argument("--codebook-normalize", action="store_true", default=False)
    parser.add_argument("--sim-vq", action="store_true", default=False)
    parser.add_argument("--save-final-only", action="store_true", default=False)


def evaluate_model(model: RqVae, eval_loader: DataLoader, temperature: float, device: torch.device) -> dict[str, float]:
    losses = []
    recon_losses = []
    rqvae_losses = []
    model.eval()
    with torch.no_grad():
        for (batch,) in eval_loader:
            batch = batch.to(device)
            output = model(batch, gumbel_t=temperature)
            losses.append(float(output.loss.item()))
            recon_losses.append(float(output.reconstruction_loss.item()))
            rqvae_losses.append(float(output.rqvae_loss.item()))
    return {
        "eval_total_loss": float(np.mean(losses)),
        "eval_reconstruction_loss": float(np.mean(recon_losses)),
        "eval_rqvae_loss": float(np.mean(rqvae_losses)),
    }


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    dataset_info = infer_dataset_info(args.dataset_dir)
    embedding_path = find_reusable_embedding(dataset_info, args.embedding_path)
    embeddings = load_embedding_matrix(embedding_path)
    train_idx, eval_idx = deterministic_train_eval_split(len(embeddings), args.train_ratio, args.seed)

    train_tensor = torch.from_numpy(embeddings[train_idx])
    eval_tensor = torch.from_numpy(embeddings[eval_idx])
    train_loader = DataLoader(TensorDataset(train_tensor), batch_size=args.batch_size, shuffle=True, drop_last=False)
    eval_loader = DataLoader(TensorDataset(eval_tensor), batch_size=args.batch_size, shuffle=False, drop_last=False)
    train_iter = iter(train_loader)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config = RqVaeConfig(
        input_dim=int(embeddings.shape[1]),
        embed_dim=args.embed_dim,
        hidden_dims=args.hidden_dims,
        codebook_size=args.codebook_size,
        codebook_kmeans_init=True,
        codebook_normalize=args.codebook_normalize,
        codebook_sim_vq=args.sim_vq,
        codebook_mode=args.codebook_mode,
        n_layers=args.n_layers,
        commitment_weight=args.commitment_weight,
    )
    model = RqVae(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    best_eval = float("inf")
    recent_total, recent_recon, recent_rq = [], [], []
    progress = tqdm(range(args.iterations), desc="Training TIGER RQ-VAE")

    def next_train_batch():
        nonlocal train_iter
        try:
            return next(train_iter)[0]
        except StopIteration:
            train_iter = iter(train_loader)
            return next(train_iter)[0]

    for step in progress:
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        for _ in range(args.gradient_accumulate_every):
            batch = next_train_batch().to(device)
            if step == 0 and config.codebook_kmeans_init:
                init_batch = train_tensor[: min(20000, len(train_tensor))].to(device)
                model(init_batch, gumbel_t=args.temperature)
            output = model(batch, gumbel_t=args.temperature)
            loss = output.loss / args.gradient_accumulate_every
            loss.backward()
            total_loss += float(loss.item())

        optimizer.step()

        recent_total.append(total_loss)
        recent_recon.append(float(output.reconstruction_loss.item()))
        recent_rq.append(float(output.rqvae_loss.item()))
        recent_total = recent_total[-1000:]
        recent_recon = recent_recon[-1000:]
        recent_rq = recent_rq[-1000:]
        progress.set_description(
            f"loss: {np.mean(recent_total):.4f}, rl: {np.mean(recent_recon):.4f}, vl: {np.mean(recent_rq):.4f}"
        )

        should_eval = (step + 1) % args.eval_every == 0 or (step + 1) == args.iterations
        should_save = (step + 1) % args.save_every == 0 or (step + 1) == args.iterations

        eval_metrics = {}
        if should_eval:
            eval_metrics = evaluate_model(model, eval_loader, args.temperature, device)
            if eval_metrics["eval_total_loss"] < best_eval:
                best_eval = eval_metrics["eval_total_loss"]
                state = {
                    "iter": step,
                    "model": model.state_dict(),
                    "model_config": asdict(config),
                    "optimizer": optimizer.state_dict(),
                    "embedding_path": embedding_path,
                    "dataset_name": dataset_info.dataset_name,
                    "eval_metrics": eval_metrics,
                    "best_eval_total_loss": best_eval,
                }
                torch.save(state, args.output_path)
            progress.write(json.dumps({"step": step + 1, **eval_metrics}, ensure_ascii=False))

        if should_save and not args.save_final_only:
            checkpoint_path = os.path.splitext(args.output_path)[0] + f"_step{step + 1}.pt"
            state = {
                "iter": step,
                "model": model.state_dict(),
                "model_config": asdict(config),
                "optimizer": optimizer.state_dict(),
                "embedding_path": embedding_path,
                "dataset_name": dataset_info.dataset_name,
                "eval_metrics": eval_metrics,
                "best_eval_total_loss": best_eval,
            }
            torch.save(state, checkpoint_path)

    if not os.path.exists(args.output_path):
        state = {
            "iter": args.iterations - 1,
            "model": model.state_dict(),
            "model_config": asdict(config),
            "optimizer": optimizer.state_dict(),
            "embedding_path": embedding_path,
            "dataset_name": dataset_info.dataset_name,
            "best_eval_total_loss": best_eval,
        }
        torch.save(state, args.output_path)


def add_build_dataset_arguments(parser):
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--embedding-path", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=512)


def build_dataset(args):
    dataset_info, output_dir = prepare_tiger_output(args.dataset_dir)
    embedding_path = find_reusable_embedding(dataset_info, args.embedding_path)
    embeddings = torch.from_numpy(load_embedding_matrix(embedding_path))

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = RqVaeConfig(**state["model_config"])
    model = RqVae(config)
    model.load_state_dict(state["model"])
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    tokenizer = SemanticIdTokenizer(model)
    item_to_tokens = tokenizer.export_item_tokens(embeddings=embeddings, batch_size=args.batch_size)

    max_last_code = max(int(tokens[-1][3:-1]) for tokens in item_to_tokens.values()) if item_to_tokens else -1
    meta = {
        "method": "TIGER",
        "dataset_name": dataset_info.dataset_name,
        "source_dataset_dir": dataset_info.dataset_dir,
        "embedding_path": os.path.abspath(embedding_path),
        "checkpoint": os.path.abspath(args.checkpoint),
        "semantic_id_dim": tokenizer.sem_ids_dim,
        "codebook_size": tokenizer.codebook_size,
        "max_dedup_code": max_last_code,
        "model_config": state["model_config"],
        "best_eval_total_loss": state.get("best_eval_total_loss"),
    }
    save_tiger_dataset(
        dataset_info=dataset_info,
        output_dir=output_dir,
        embeddings=embeddings.numpy(),
        item_to_tokens=item_to_tokens,
        meta=meta,
    )
    torch.save(
        state,
        os.path.join(output_dir, "quantizer.pt"),
    )
    print(f"TIGER dataset exported to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)

    train_parser = subcommands.add_parser("train", help="Train the TIGER RQ-VAE tokenizer.")
    add_train_arguments(train_parser)
    train_parser.set_defaults(run=train)

    build_parser = subcommands.add_parser("build-dataset", help="Export SIDs from a trained checkpoint.")
    add_build_dataset_arguments(build_parser)
    build_parser.set_defaults(run=build_dataset)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
