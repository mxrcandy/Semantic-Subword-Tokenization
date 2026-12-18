#!/usr/bin/env python3
"""Build SARQ-inspired post-hoc variable-depth SID datasets.

This script does not retrain the quantizer. It starts from an existing fixed
SID index and chooses an item-specific stop depth from prefix ambiguity stats.
The output keeps base SID tokens only; shorter SIDs are prefixes of the original
fixed SID.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


BASE_TOKEN_RE = re.compile(r"<[a-z]_\d+>")


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def dump_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def infer_dataset_prefix(dataset_dir: Path) -> str:
    index_files = sorted(dataset_dir.glob("*.index.json"))
    if not index_files:
        raise FileNotFoundError(f"No *.index.json found under {dataset_dir}")
    return index_files[0].name[: -len(".index.json")]


def sid_string(tokens: list[str] | tuple[str, ...]) -> str:
    return "".join(tokens)


def entropy_from_weights(weights: list[float]) -> float:
    total = sum(weight for weight in weights if weight > 0)
    if total <= 0:
        return 0.0
    entropy = 0.0
    for weight in weights:
        if weight <= 0:
            continue
        prob = weight / total
        entropy -= prob * math.log(prob)
    return entropy


def load_item_weights(index_data: dict[str, list[str]], sid2pid_path: Path) -> dict[str, float]:
    weights = {item_id: 1.0 for item_id in index_data}
    if not sid2pid_path.exists():
        return weights

    sid_to_items: dict[str, list[str]] = defaultdict(list)
    for item_id, tokens in index_data.items():
        sid_to_items[sid_string(tokens)].append(item_id)

    for sid, candidates in load_json(sid2pid_path).items():
        total = 0
        if isinstance(candidates, list):
            for candidate in candidates:
                if isinstance(candidate, dict):
                    total += int(candidate.get("count", 0))
                else:
                    total += 1
        for item_id in sid_to_items.get(sid, []):
            weights[item_id] = float(max(total, 1))
    return weights


def build_prefix_stats(
    index_data: dict[str, list[str]],
    item_weights: dict[str, float],
    max_depth: int,
) -> dict[tuple[str, ...], dict[str, float]]:
    prefix_items: dict[tuple[str, ...], list[tuple[str, float]]] = defaultdict(list)
    for item_id, tokens in index_data.items():
        weight = float(item_weights.get(item_id, 1.0))
        for depth in range(1, min(max_depth, len(tokens)) + 1):
            prefix_items[tuple(tokens[:depth])].append((item_id, weight))

    stats: dict[tuple[str, ...], dict[str, float]] = {}
    for prefix, items in prefix_items.items():
        weights = [weight for _, weight in items]
        item_count = len(items)
        entropy = entropy_from_weights(weights)
        max_entropy = math.log(item_count) if item_count > 1 else 0.0
        norm_entropy = entropy / max_entropy if max_entropy > 0 else 0.0
        total_weight = sum(weights)
        max_weight = max(weights) if weights else 0.0
        dominance = max_weight / total_weight if total_weight > 0 else 1.0
        stats[prefix] = {
            "num_items": float(item_count),
            "total_weight": total_weight,
            "entropy": entropy,
            "norm_entropy": norm_entropy,
            "dominance": dominance,
        }
    return stats


def choose_sarq_depth(
    tokens: list[str],
    prefix_stats: dict[tuple[str, ...], dict[str, float]],
    min_depth: int,
    max_depth: int,
    entropy_threshold: float,
    dominance_threshold: float,
    marginal_gain_threshold: float,
) -> tuple[int, str]:
    max_depth = min(max_depth, len(tokens))
    prev_entropy = None
    for depth in range(min_depth, max_depth + 1):
        prefix = tuple(tokens[:depth])
        stats = prefix_stats[prefix]
        norm_entropy = float(stats["norm_entropy"])
        dominance = float(stats["dominance"])
        if norm_entropy <= entropy_threshold or dominance >= dominance_threshold:
            return depth, "low_entropy_or_high_dominance"
        if prev_entropy is not None:
            gain = prev_entropy - norm_entropy
            if gain <= marginal_gain_threshold:
                return depth, "small_marginal_entropy_gain"
        prev_entropy = norm_entropy
    return max_depth, "max_depth"


def build_new_index(
    index_data: dict[str, list[str]],
    item_weights: dict[str, float],
    min_depth: int,
    max_depth: int,
    entropy_threshold: float,
    dominance_threshold: float,
    marginal_gain_threshold: float,
) -> tuple[dict[str, list[str]], dict[str, str], dict[str, Any]]:
    prefix_stats = build_prefix_stats(index_data, item_weights, max_depth=max_depth)
    new_index: dict[str, list[str]] = {}
    old_sid_to_new: dict[str, str] = {}
    decisions: dict[str, Any] = {}

    for item_id, tokens in index_data.items():
        depth, reason = choose_sarq_depth(
            tokens=tokens,
            prefix_stats=prefix_stats,
            min_depth=min_depth,
            max_depth=max_depth,
            entropy_threshold=entropy_threshold,
            dominance_threshold=dominance_threshold,
            marginal_gain_threshold=marginal_gain_threshold,
        )
        new_tokens = tokens[:depth]
        new_index[item_id] = new_tokens
        old_sid_to_new[sid_string(tokens)] = sid_string(new_tokens)
        stats = prefix_stats[tuple(new_tokens)]
        decisions[item_id] = {
            "old_tokens": tokens,
            "new_tokens": new_tokens,
            "depth": depth,
            "reason": reason,
            "prefix_num_items": int(stats["num_items"]),
            "prefix_total_weight": stats["total_weight"],
            "prefix_norm_entropy": stats["norm_entropy"],
            "prefix_dominance": stats["dominance"],
        }
    return new_index, old_sid_to_new, decisions


def rewrite_sid_text(text: str, old_sid_to_new: dict[str, str], item_token_size: int) -> str:
    tokens = BASE_TOKEN_RE.findall(text)
    if not tokens:
        return text
    if len(tokens) % item_token_size != 0:
        raise ValueError(
            f"Cannot split SID text into chunks of {item_token_size}: "
            f"num_tokens={len(tokens)} text={text[:120]}"
        )
    rewritten: list[str] = []
    for start in range(0, len(tokens), item_token_size):
        old_sid = sid_string(tokens[start : start + item_token_size])
        rewritten.append(old_sid_to_new[old_sid])
    return "".join(rewritten)


def rewrite_split_file(input_path: Path, output_path: Path, old_sid_to_new: dict[str, str], item_token_size: int) -> int:
    samples = load_json(input_path)
    for sample in samples:
        sample["text"] = rewrite_sid_text(str(sample["text"]), old_sid_to_new, item_token_size)
        if "sid_ground_truth" in sample:
            sample["sid_ground_truth"] = [
                rewrite_sid_text(str(target), old_sid_to_new, item_token_size)
                for target in sample["sid_ground_truth"]
            ]
    dump_json(output_path, samples)
    return len(samples)


def rewrite_sid2pid(sid2pid_path: Path, output_path: Path, old_sid_to_new: dict[str, str]) -> None:
    old_sid2pid = load_json(sid2pid_path)
    new_sid2pid: dict[str, list[Any]] = {}
    for old_sid, candidates in old_sid2pid.items():
        new_sid = old_sid_to_new.get(old_sid)
        if new_sid is not None:
            new_sid2pid.setdefault(new_sid, []).extend(candidates)
    dump_json(output_path, new_sid2pid)


def copy_support_files(input_dir: Path, output_dir: Path, prefix: str) -> None:
    for src in input_dir.iterdir():
        if src.is_dir():
            continue
        if src.name in {
            f"{prefix}.index.json",
            f"{prefix}.sid2pid.json",
            "train_data.json",
            "val_data.json",
            "test_data.json",
        }:
            continue
        if "seq2seq" in src.name or src.name.startswith("prefix_pair_augmentation_"):
            continue
        if src.suffix in {".json", ".npy", ".pt", ".pkl", ".npz", ".py"} or src.name.endswith(".json"):
            shutil.copy2(src, output_dir / src.name)


def percentile(values: list[int], q: float) -> float:
    if not values:
        return math.nan
    values = sorted(values)
    pos = (len(values) - 1) * q / 100.0
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(values[lo])
    return float(values[lo] * (hi - pos) + values[hi] * (pos - lo))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--min-depth", type=int, default=2)
    parser.add_argument("--max-depth", type=int, default=4)
    parser.add_argument("--entropy-threshold", type=float, default=0.25)
    parser.add_argument("--dominance-threshold", type=float, default=0.75)
    parser.add_argument("--marginal-gain-threshold", type=float, default=0.02)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(f"Output directory exists: {args.output_dir}. Use --overwrite to replace.")
        shutil.rmtree(args.output_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    prefix = infer_dataset_prefix(args.input_dir)
    index_path = args.input_dir / f"{prefix}.index.json"
    sid2pid_path = args.input_dir / f"{prefix}.sid2pid.json"
    index_data: dict[str, list[str]] = load_json(index_path)
    item_token_size = len(next(iter(index_data.values())))
    max_depth = min(args.max_depth, item_token_size)
    item_weights = load_item_weights(index_data, sid2pid_path)
    new_index, old_sid_to_new, decisions = build_new_index(
        index_data=index_data,
        item_weights=item_weights,
        min_depth=args.min_depth,
        max_depth=max_depth,
        entropy_threshold=args.entropy_threshold,
        dominance_threshold=args.dominance_threshold,
        marginal_gain_threshold=args.marginal_gain_threshold,
    )

    dump_json(args.output_dir / f"{prefix}.index.json", new_index)
    if sid2pid_path.exists():
        rewrite_sid2pid(sid2pid_path, args.output_dir / f"{prefix}.sid2pid.json", old_sid_to_new)

    split_counts = {}
    for filename in ("train_data.json", "val_data.json", "test_data.json"):
        input_path = args.input_dir / filename
        if input_path.exists():
            split_counts[filename] = rewrite_split_file(input_path, args.output_dir / filename, old_sid_to_new, item_token_size)

    copy_support_files(args.input_dir, args.output_dir, prefix)

    lengths = [len(tokens) for tokens in new_index.values()]
    length_distribution = dict(sorted(Counter(lengths).items()))
    sid_collision_sizes = Counter(sid_string(tokens) for tokens in new_index.values())
    collision_distribution = dict(sorted(Counter(sid_collision_sizes.values()).items()))
    meta = {
        "method": "posthoc_sarq_prefix_stop",
        "source_dataset": str(args.input_dir),
        "dataset_prefix": prefix,
        "min_depth": args.min_depth,
        "max_depth": max_depth,
        "entropy_threshold": args.entropy_threshold,
        "dominance_threshold": args.dominance_threshold,
        "marginal_gain_threshold": args.marginal_gain_threshold,
        "num_items": len(index_data),
        "avg_len_before": item_token_size,
        "avg_len_after": sum(lengths) / max(len(lengths), 1),
        "length_distribution_after": length_distribution,
        "p50_len_after": percentile(lengths, 50),
        "p90_len_after": percentile(lengths, 90),
        "p99_len_after": percentile(lengths, 99),
        "num_unique_sids": len(sid_collision_sizes),
        "num_collided_sids": sum(1 for size in sid_collision_sizes.values() if size > 1),
        "max_collision_size": max(sid_collision_sizes.values(), default=0),
        "collision_size_distribution": collision_distribution,
        "split_counts": split_counts,
        "decisions": decisions,
    }
    dump_json(args.output_dir / "posthoc_sarq_meta.json", meta)
    print(f"Wrote SARQ-inspired dataset to {args.output_dir}")
    print(f"avg_len: {meta['avg_len_before']:.3f} -> {meta['avg_len_after']:.3f}")
    print(f"length_distribution={length_distribution}")
    print(f"unique_sids={meta['num_unique_sids']} collided_sids={meta['num_collided_sids']} max_collision={meta['max_collision_size']}")


if __name__ == "__main__":
    main()
