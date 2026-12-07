from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class ResidualKMeansConfig:
    num_hierarchies: int
    codebook_size: int
    codebook_sizes: Optional[List[int]] = None
    normalize_residuals: bool = True
    assignment_constraint: str = "none"
    max_cluster_size_factor: float = 1.25
    balanced_refine_iters: int = 3
    sinkhorn_epsilon: float = 0.03
    sinkhorn_iters: int = 60
    conflict_repair: str = "none"
    repair_topk: int = 8
    repair_max_suffix_depth: int = 3
    repair_candidate_limit: int = 512
    batch_size: int = 2048
    max_iter: int = 100
    n_init: int = 3
    random_state: int = 42


class ResidualKMeansTokenizer:
    def __init__(self, config: ResidualKMeansConfig):
        self.config = config
        self.codebooks_: List[np.ndarray] = []
        self.embedding_dim_: Optional[int] = None
        self.fit_codes_: Optional[np.ndarray] = None
        self.assignment_stats_: List[dict] = []
        self.layer_distortion_stats_: List[dict] = []
        self.effective_num_hierarchies_: int = 0
        self.adaptive_stop_triggered_: bool = False
        self.adaptive_stop_reason_: Optional[str] = None
        self.repair_stats_: dict = {}

    @staticmethod
    def _mean_squared_distortion(residuals: np.ndarray) -> float:
        return float(np.mean(np.sum(residuals**2, axis=1)))

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        norms = np.clip(norms, a_min=1e-12, a_max=None)
        return x / norms

    @staticmethod
    def _squared_distances(x: np.ndarray, codebook: np.ndarray) -> np.ndarray:
        return (
            np.sum(x**2, axis=1, keepdims=True)
            + np.sum(codebook**2, axis=1)[None, :]
            - 2.0 * x @ codebook.T
        )

    @staticmethod
    def _recompute_codebook(
        x: np.ndarray, labels: np.ndarray, old_codebook: np.ndarray
    ) -> np.ndarray:
        codebook = old_codebook.copy()
        for cluster_id in range(old_codebook.shape[0]):
            mask = labels == cluster_id
            if np.any(mask):
                codebook[cluster_id] = x[mask].mean(axis=0)
        return codebook.astype(np.float32, copy=False)

    def _max_cluster_size(self, num_items: int, codebook_size: int) -> int:
        factor = float(self.config.max_cluster_size_factor)
        if factor < 1.0:
            raise ValueError("max_cluster_size_factor must be >= 1.0")
        return int(np.ceil((num_items / max(codebook_size, 1)) * factor))

    def _assign_with_max_cluster_size(
        self, x: np.ndarray, codebook: np.ndarray, max_cluster_size: int
    ) -> np.ndarray:
        num_items, codebook_size = x.shape[0], codebook.shape[0]
        if max_cluster_size * codebook_size < num_items:
            raise ValueError(
                "max_cluster_size is too small for a feasible assignment: "
                f"{max_cluster_size} * {codebook_size} < {num_items}"
            )

        distances = self._squared_distances(x, codebook)
        nearest_order = np.argsort(distances, axis=1)
        if codebook_size > 1:
            two_best = np.partition(distances, kth=1, axis=1)[:, :2]
            regret = two_best[:, 1] - two_best[:, 0]
        else:
            regret = np.zeros(num_items, dtype=np.float32)
        item_order = np.lexsort((distances.min(axis=1), -regret))

        labels = np.full(num_items, -1, dtype=np.int64)
        cluster_sizes = np.zeros(codebook_size, dtype=np.int64)
        for item_idx in item_order:
            for cluster_id in nearest_order[item_idx]:
                if cluster_sizes[cluster_id] < max_cluster_size:
                    labels[item_idx] = int(cluster_id)
                    cluster_sizes[cluster_id] += 1
                    break
            if labels[item_idx] < 0:
                # This should be unreachable when total capacity is feasible, but keeps
                # the quantizer robust if numerical or sorting edge cases appear.
                cluster_id = int(np.argmin(cluster_sizes))
                labels[item_idx] = cluster_id
                cluster_sizes[cluster_id] += 1
        return labels

    def _fit_size_constrained_layer(
        self,
        x: np.ndarray,
        initial_codebook: np.ndarray,
        layer_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        codebook = initial_codebook.astype(np.float32, copy=True)
        max_cluster_size = self._max_cluster_size(x.shape[0], codebook.shape[0])
        refine_iters = max(1, int(self.config.balanced_refine_iters))
        labels = None
        for _ in range(refine_iters):
            labels = self._assign_with_max_cluster_size(x, codebook, max_cluster_size)
            codebook = self._recompute_codebook(x, labels, codebook)

        counts = np.bincount(labels, minlength=codebook.shape[0])
        stats = {
            "layer": int(layer_idx),
            "constraint": "max_size",
            "max_cluster_size": int(max_cluster_size),
            "min_assigned": int(counts.min()),
            "max_assigned": int(counts.max()),
            "mean_assigned": float(counts.mean()),
            "std_assigned": float(counts.std()),
        }
        return labels.astype(np.int64, copy=False), codebook, stats

    def _sinkhorn_transport(self, distances: np.ndarray) -> np.ndarray:
        epsilon = float(self.config.sinkhorn_epsilon)
        if epsilon <= 0:
            raise ValueError("sinkhorn_epsilon must be > 0")
        logits = -(distances - distances.min(axis=1, keepdims=True)) / epsilon
        logits = np.clip(logits, -60.0, 0.0)
        transport = np.exp(logits).astype(np.float64, copy=False) + 1e-12

        num_items, codebook_size = transport.shape
        row_target = 1.0
        col_target = num_items / max(codebook_size, 1)
        for _ in range(max(1, int(self.config.sinkhorn_iters))):
            transport *= row_target / np.clip(
                transport.sum(axis=1, keepdims=True), a_min=1e-12, a_max=None
            )
            transport *= col_target / np.clip(
                transport.sum(axis=0, keepdims=True), a_min=1e-12, a_max=None
            )
        transport *= row_target / np.clip(
            transport.sum(axis=1, keepdims=True), a_min=1e-12, a_max=None
        )
        return transport.astype(np.float32, copy=False)

    def _assign_from_transport(
        self, transport: np.ndarray, distances: np.ndarray, max_cluster_size: int
    ) -> np.ndarray:
        num_items, codebook_size = transport.shape
        nearest_order = np.argsort(-transport, axis=1)
        if codebook_size > 1:
            two_best = np.partition(transport, kth=codebook_size - 2, axis=1)[:, -2:]
            confidence = two_best[:, 1] - two_best[:, 0]
        else:
            confidence = np.ones(num_items, dtype=np.float32)
        item_order = np.lexsort((distances.min(axis=1), -confidence))

        labels = np.full(num_items, -1, dtype=np.int64)
        cluster_sizes = np.zeros(codebook_size, dtype=np.int64)
        for item_idx in item_order:
            for cluster_id in nearest_order[item_idx]:
                if cluster_sizes[cluster_id] < max_cluster_size:
                    labels[item_idx] = int(cluster_id)
                    cluster_sizes[cluster_id] += 1
                    break
            if labels[item_idx] < 0:
                cluster_id = int(np.argmin(cluster_sizes))
                labels[item_idx] = cluster_id
                cluster_sizes[cluster_id] += 1
        return labels

    def _fit_sinkhorn_balanced_layer(
        self,
        x: np.ndarray,
        initial_codebook: np.ndarray,
        layer_idx: int,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        codebook = initial_codebook.astype(np.float32, copy=True)
        max_cluster_size = int(np.ceil(x.shape[0] / max(codebook.shape[0], 1)))
        refine_iters = max(1, int(self.config.balanced_refine_iters))
        labels = None
        transport = None
        for _ in range(refine_iters):
            distances = self._squared_distances(x, codebook)
            transport = self._sinkhorn_transport(distances)
            labels = self._assign_from_transport(transport, distances, max_cluster_size)
            codebook = self._recompute_codebook(x, labels, codebook)

        counts = np.bincount(labels, minlength=codebook.shape[0])
        stats = {
            "layer": int(layer_idx),
            "constraint": "sinkhorn_balanced",
            "max_cluster_size": int(max_cluster_size),
            "min_assigned": int(counts.min()),
            "max_assigned": int(counts.max()),
            "mean_assigned": float(counts.mean()),
            "std_assigned": float(counts.std()),
            "sinkhorn_epsilon": float(self.config.sinkhorn_epsilon),
            "sinkhorn_iters": int(self.config.sinkhorn_iters),
            "transport_col_sum_std": float(transport.sum(axis=0).std()) if transport is not None else 0.0,
        }
        return labels.astype(np.int64, copy=False), codebook, stats

    def fit(self, embeddings: np.ndarray) -> "ResidualKMeansTokenizer":
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got {embeddings.shape}")

        residuals = embeddings.astype(np.float32, copy=True)
        self.embedding_dim_ = residuals.shape[1]
        self.codebooks_ = []
        self.fit_codes_ = None
        self.assignment_stats_ = []
        self.layer_distortion_stats_ = []
        self.effective_num_hierarchies_ = 0
        self.adaptive_stop_triggered_ = False
        self.adaptive_stop_reason_ = None
        self.repair_stats_ = {}
        codebook_sizes = self._resolve_codebook_sizes()
        fit_codes = []

        for layer_idx in range(self.config.num_hierarchies):
            codebook_size = codebook_sizes[layer_idx]
            fit_input = (
                self._normalize(residuals) if self.config.normalize_residuals else residuals
            )
            kmeans = MiniBatchKMeans(
                n_clusters=codebook_size,
                batch_size=min(self.config.batch_size, len(fit_input)),
                max_iter=self.config.max_iter,
                n_init=self.config.n_init,
                random_state=self.config.random_state + layer_idx,
                reassignment_ratio=0.0,
            )
            labels = kmeans.fit_predict(fit_input)
            codebook = kmeans.cluster_centers_.astype(np.float32, copy=False)

            if self.config.assignment_constraint == "max_size":
                labels, codebook, stats = self._fit_size_constrained_layer(
                    fit_input, codebook, layer_idx
                )
                self.assignment_stats_.append(stats)
            elif self.config.assignment_constraint == "sinkhorn_balanced":
                labels, codebook, stats = self._fit_sinkhorn_balanced_layer(
                    fit_input, codebook, layer_idx
                )
                self.assignment_stats_.append(stats)
            elif self.config.assignment_constraint != "none":
                raise ValueError(
                    f"Unsupported assignment_constraint: {self.config.assignment_constraint}"
                )

            self.codebooks_.append(codebook)
            fit_codes.append(labels.astype(np.int64, copy=False))
            residuals = residuals - codebook[labels]

        self.fit_codes_ = np.stack(fit_codes, axis=1)
        self.effective_num_hierarchies_ = len(self.codebooks_)
        return self

    def _resolve_codebook_sizes(self) -> List[int]:
        if self.config.codebook_sizes is None:
            return [int(self.config.codebook_size)] * int(self.config.num_hierarchies)
        if len(self.config.codebook_sizes) != int(self.config.num_hierarchies):
            raise ValueError(
                "codebook_sizes length must match num_hierarchies: "
                f"{len(self.config.codebook_sizes)} vs {self.config.num_hierarchies}"
            )
        return [int(size) for size in self.config.codebook_sizes]

    def predict(self, embeddings: np.ndarray) -> np.ndarray:
        if not self.codebooks_:
            raise RuntimeError("Tokenizer is not fitted yet.")
        if embeddings.ndim != 2:
            raise ValueError(f"Expected 2D embeddings, got {embeddings.shape}")

        residuals = embeddings.astype(np.float32, copy=True)
        all_codes = []
        for codebook in self.codebooks_:
            assign_input = (
                self._normalize(residuals) if self.config.normalize_residuals else residuals
            )
            distances = self._squared_distances(assign_input, codebook)
            labels = np.argmin(distances, axis=1).astype(np.int64)
            all_codes.append(labels)
            residuals = residuals - codebook[labels]
        return np.stack(all_codes, axis=1)

    def _last_layer_distances(self, embeddings: np.ndarray, codes: np.ndarray) -> np.ndarray:
        residuals = embeddings.astype(np.float32, copy=True)
        for layer_idx, codebook in enumerate(self.codebooks_[:-1]):
            residuals = residuals - codebook[codes[:, layer_idx]]
        assign_input = self._normalize(residuals) if self.config.normalize_residuals else residuals
        return self._squared_distances(assign_input, self.codebooks_[-1])

    @staticmethod
    def _leaf_stats(codes: np.ndarray) -> dict:
        counts = np.array(list(Counter(map(tuple, codes.tolist())).values()), dtype=np.int64)
        num_items = int(counts.sum())
        unique = int(len(counts))
        conflict_mask = counts > 1
        conflict_items = int(counts[conflict_mask].sum())
        return {
            "num_items": num_items,
            "unique_codes": unique,
            "collision_rate": float(1.0 - unique / max(num_items, 1)),
            "conflict_item_rate": float(conflict_items / max(num_items, 1)),
            "max_multiplicity": int(counts.max()) if counts.size else 0,
        }

    def _repair_final_layer_collisions(
        self, embeddings: np.ndarray, codes: np.ndarray
    ) -> np.ndarray:
        if codes.ndim != 2 or codes.shape[1] < 2:
            raise ValueError(f"Expected codes with shape [N, L>=2], got {codes.shape}")

        repaired = codes.copy()
        before = self._leaf_stats(repaired)
        full_groups = defaultdict(list)
        occupied_by_prefix = defaultdict(set)
        for item_idx, code in enumerate(repaired.tolist()):
            full_groups[tuple(code)].append(item_idx)
            occupied_by_prefix[tuple(code[:-1])].add(int(code[-1]))

        distances = self._last_layer_distances(embeddings, repaired)
        num_last_codes = distances.shape[1]
        reassigned = 0
        unresolved = 0
        extra_distance = []

        for full_code, item_indices in full_groups.items():
            if len(item_indices) <= 1:
                continue

            prefix = full_code[:-1]
            current_last = int(full_code[-1])
            current_distances = distances[item_indices, current_last]
            keep_local_idx = int(np.argmin(current_distances))
            keep_item_idx = item_indices[keep_local_idx]
            repair_item_indices = [idx for idx in item_indices if idx != keep_item_idx]

            for item_idx in repair_item_indices:
                occupied = occupied_by_prefix[prefix]
                available = np.array(
                    [cluster_id for cluster_id in range(num_last_codes) if cluster_id not in occupied],
                    dtype=np.int64,
                )
                if available.size == 0:
                    unresolved += 1
                    continue
                best_local = int(np.argmin(distances[item_idx, available]))
                new_last = int(available[best_local])
                old_distance = float(distances[item_idx, current_last])
                new_distance = float(distances[item_idx, new_last])
                repaired[item_idx, -1] = new_last
                occupied.add(new_last)
                reassigned += 1
                extra_distance.append(new_distance - old_distance)

        after = self._leaf_stats(repaired)
        self.repair_stats_ = {
            "repair": "final_layer_reassign",
            "before": before,
            "after": after,
            "reassigned_items": int(reassigned),
            "unresolved_items": int(unresolved),
            "mean_extra_last_layer_distance": float(np.mean(extra_distance)) if extra_distance else 0.0,
            "max_extra_last_layer_distance": float(np.max(extra_distance)) if extra_distance else 0.0,
        }
        return repaired

    def _prefix_residual(self, embedding: np.ndarray, prefix: tuple[int, ...]) -> np.ndarray:
        residual = embedding.astype(np.float32, copy=True)
        for layer_idx, cluster_id in enumerate(prefix):
            residual = residual - self.codebooks_[layer_idx][cluster_id]
        return residual

    def _topk_layer_choices(self, residual: np.ndarray, layer_idx: int, topk: int):
        assign_input = self._normalize(residual[None, :]) if self.config.normalize_residuals else residual[None, :]
        distances = self._squared_distances(assign_input, self.codebooks_[layer_idx])[0]
        top_indices = np.argpartition(distances, kth=min(topk, distances.size) - 1)[:topk]
        top_indices = top_indices[np.argsort(distances[top_indices])]
        return [(int(idx), float(distances[idx])) for idx in top_indices]

    def _suffix_candidates(
        self,
        embedding: np.ndarray,
        fixed_prefix: tuple[int, ...],
        start_layer: int,
        topk: int,
        candidate_limit: int,
    ) -> list[tuple[tuple[int, ...], float]]:
        candidates: list[tuple[tuple[int, ...], float]] = []

        def dfs(layer_idx: int, residual: np.ndarray, path: list[int], cost: float) -> None:
            if len(candidates) >= candidate_limit:
                return
            if layer_idx >= len(self.codebooks_):
                candidates.append((tuple(list(fixed_prefix) + path), float(cost)))
                return
            for cluster_id, distance in self._topk_layer_choices(residual, layer_idx, topk):
                next_residual = residual - self.codebooks_[layer_idx][cluster_id]
                dfs(layer_idx + 1, next_residual, path + [cluster_id], cost + distance)

        dfs(start_layer, self._prefix_residual(embedding, fixed_prefix), [], 0.0)
        candidates.sort(key=lambda item: item[1])
        return candidates[:candidate_limit]

    def _repair_multilayer_collisions(
        self, embeddings: np.ndarray, codes: np.ndarray
    ) -> np.ndarray:
        if codes.ndim != 2 or codes.shape[1] < 2:
            raise ValueError(f"Expected codes with shape [N, L>=2], got {codes.shape}")

        repaired = codes.copy()
        before = self._leaf_stats(repaired)
        code_rows = [tuple(row) for row in repaired.tolist()]
        code_to_indices = defaultdict(list)
        for item_idx, code in enumerate(code_rows):
            code_to_indices[code].append(item_idx)
        code_counter = Counter(code_rows)
        # Reserve every currently used full-code first, so repaired items only move to
        # genuinely unused codes rather than stealing another conflict group's original leaf.
        occupied = set(code_counter.keys())
        conflict_groups = [
            (code, code_to_indices[code])
            for code, count in code_counter.items()
            if count > 1
        ]

        topk = max(1, int(self.config.repair_topk))
        max_suffix_depth = min(len(self.codebooks_), max(1, int(self.config.repair_max_suffix_depth)))
        candidate_limit = max(1, int(self.config.repair_candidate_limit))
        reassigned = 0
        unresolved = 0
        changed_depths = Counter()
        extra_costs = []

        for original_code, item_indices in conflict_groups:
            original_code = tuple(int(v) for v in original_code)
            original_candidates = []
            for item_idx in item_indices:
                current_candidates = []
                for suffix_depth in range(1, max_suffix_depth + 1):
                    start_layer = len(self.codebooks_) - suffix_depth
                    fixed_prefix = original_code[:start_layer]
                    candidates = self._suffix_candidates(
                        embeddings[item_idx],
                        fixed_prefix=fixed_prefix,
                        start_layer=start_layer,
                        topk=topk,
                        candidate_limit=candidate_limit,
                    )
                    for candidate_code, cost in candidates:
                        current_candidates.append((candidate_code, cost, suffix_depth))
                current_candidates.sort(key=lambda item: item[1])
                original_candidates.append((item_idx, current_candidates))

            keep_idx = None
            keep_cost = float("inf")
            for item_idx, candidates in original_candidates:
                for candidate_code, cost, _ in candidates:
                    if candidate_code == original_code and cost < keep_cost:
                        keep_idx = item_idx
                        keep_cost = cost
                        break
            if keep_idx is None:
                keep_idx = item_indices[0]
                keep_cost = 0.0
            for item_idx, candidates in original_candidates:
                if item_idx == keep_idx:
                    continue
                chosen = None
                original_cost = None
                for candidate_code, cost, suffix_depth in candidates:
                    if candidate_code == original_code and original_cost is None:
                        original_cost = cost
                    if candidate_code not in occupied:
                        chosen = (candidate_code, cost, suffix_depth)
                        break
                if chosen is None:
                    unresolved += 1
                    continue
                candidate_code, cost, suffix_depth = chosen
                repaired[item_idx] = np.array(candidate_code, dtype=np.int64)
                occupied.add(candidate_code)
                reassigned += 1
                changed_depths[suffix_depth] += 1
                if original_cost is not None:
                    extra_costs.append(float(cost - original_cost))

        after = self._leaf_stats(repaired)
        self.repair_stats_ = {
            "repair": "multi_layer_search",
            "before": before,
            "after": after,
            "reassigned_items": int(reassigned),
            "unresolved_items": int(unresolved),
            "topk": int(topk),
            "max_suffix_depth": int(max_suffix_depth),
            "candidate_limit": int(candidate_limit),
            "changed_suffix_depth_counts": {str(k): int(v) for k, v in sorted(changed_depths.items())},
            "mean_extra_suffix_cost": float(np.mean(extra_costs)) if extra_costs else 0.0,
            "max_extra_suffix_cost": float(np.max(extra_costs)) if extra_costs else 0.0,
        }
        return repaired

    def fit_predict(self, embeddings: np.ndarray) -> np.ndarray:
        self.fit(embeddings)
        if self.config.assignment_constraint in {"max_size", "sinkhorn_balanced"} and self.fit_codes_ is not None:
            codes = self.fit_codes_.copy()
        else:
            codes = self.predict(embeddings)

        if self.config.conflict_repair == "final_layer_reassign":
            if codes.shape[1] < 2:
                self.repair_stats_ = {
                    "repair": "final_layer_reassign_skipped",
                    "reason": "requires_at_least_2_layers",
                    "num_layers": int(codes.shape[1]),
                }
            else:
                codes = self._repair_final_layer_collisions(embeddings, codes)
        elif self.config.conflict_repair == "multi_layer_search":
            if codes.shape[1] < 2:
                self.repair_stats_ = {
                    "repair": "multi_layer_search_skipped",
                    "reason": "requires_at_least_2_layers",
                    "num_layers": int(codes.shape[1]),
                }
            else:
                codes = self._repair_multilayer_collisions(embeddings, codes)
        elif self.config.conflict_repair != "none":
            raise ValueError(f"Unsupported conflict_repair: {self.config.conflict_repair}")
        return codes
