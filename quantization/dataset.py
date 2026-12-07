import json
import os
import shutil
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Union

@dataclass
class DatasetInfo:
    dataset_dir: str
    dataset_name: str
    item_path: str
    inter_path: str


def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def infer_dataset_info(dataset_dir: str) -> DatasetInfo:
    dataset_dir = os.path.abspath(dataset_dir)
    item_files = sorted(
        f for f in os.listdir(dataset_dir) if f.endswith(".item.json")
    )
    inter_files = sorted(
        f for f in os.listdir(dataset_dir) if f.endswith(".inter.json")
    )
    if len(item_files) != 1 or len(inter_files) != 1:
        raise ValueError(
            f"Expected exactly one *.item.json and one *.inter.json in {dataset_dir}, "
            f"got item={item_files}, inter={inter_files}"
        )

    dataset_name = item_files[0][: -len(".item.json")]
    inter_name = inter_files[0][: -len(".inter.json")]
    if dataset_name != inter_name:
        raise ValueError(
            f"Dataset name mismatch: item={dataset_name}, inter={inter_name}"
        )

    return DatasetInfo(
        dataset_dir=dataset_dir,
        dataset_name=dataset_name,
        item_path=os.path.join(dataset_dir, item_files[0]),
        inter_path=os.path.join(dataset_dir, inter_files[0]),
    )


def make_output_dataset_dir(dataset_dir: str, method_suffix: str, dataset_name: Optional[str] = None) -> str:
    dataset_dir = os.path.abspath(dataset_dir)
    parent = os.path.dirname(dataset_dir)
    base = dataset_name or os.path.basename(dataset_dir.rstrip(os.sep))
    return os.path.join(parent, f"{base}_{method_suffix}")


def prepare_output_dataset_dir(dataset_info: DatasetInfo, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    shutil.copy2(
        dataset_info.item_path,
        os.path.join(output_dir, os.path.basename(dataset_info.item_path)),
    )
    shutil.copy2(
        dataset_info.inter_path,
        os.path.join(output_dir, os.path.basename(dataset_info.inter_path)),
    )


def build_train_data(item_to_tokens: Dict[str, List[str]], user_to_items: Dict[str, List[int]]) -> List[Dict[str, str]]:
    def get_rq_str(item_id: int):
        tokens = item_to_tokens.get(str(item_id))
        return None if tokens is None else "".join(tokens)

    train_data = []
    for user_id, items in user_to_items.items():
        if len(items) < 2:
            continue
        history_rq_parts = []
        for item in items[:-1]:
            rq_str = get_rq_str(item)
            if rq_str:
                history_rq_parts.append(rq_str)
        if not history_rq_parts:
            continue
        sid_ground_truth = get_rq_str(items[-1])
        if not sid_ground_truth:
            continue
        pid_ground_truth = str(items[-1])
        train_data.append(
            {
                "text": "".join(history_rq_parts),
                "sid_ground_truth": [sid_ground_truth],
                "pid_ground_truth": [pid_ground_truth],
                "user_id": user_id,
            }
        )
    return train_data


def _build_eval_record(
    user_id: str,
    history_items: Sequence[int],
    target_item: int,
    item_to_tokens: Dict[str, List[str]],
) -> Optional[Dict[str, object]]:
    history_rq_parts = []
    for item in history_items:
        rq_str = item_to_tokens.get(str(item))
        if rq_str is None:
            return None
        history_rq_parts.append("".join(rq_str))

    target_rq = item_to_tokens.get(str(target_item))
    if target_rq is None or not history_rq_parts:
        return None

    return {
        "text": "".join(history_rq_parts),
        "sid_ground_truth": ["".join(target_rq)],
        "pid_ground_truth": [str(target_item)],
        "user_id": user_id,
    }


def build_train_val_test_datasets(
    item_to_tokens: Dict[str, List[str]],
    user_to_items: Dict[str, List[int]],
) -> Dict[str, object]:
    train_user_to_items: Dict[str, List[int]] = {}
    val_data: List[Dict[str, object]] = []
    test_data: List[Dict[str, object]] = []

    skipped_train_examples = 0
    skipped_val_examples = 0
    skipped_test_examples = 0
    skipped_missing_token = 0

    for user_id, items in user_to_items.items():
        normalized_items = [int(item_id) for item_id in items]
        if len(normalized_items) >= 4:
            train_user_to_items[user_id] = normalized_items[:-2]
        else:
            skipped_train_examples += 1

        if len(normalized_items) >= 2:
            test_record = _build_eval_record(
                user_id=user_id,
                history_items=normalized_items[:-1],
                target_item=normalized_items[-1],
                item_to_tokens=item_to_tokens,
            )
            if test_record is None:
                skipped_test_examples += 1
                skipped_missing_token += 1
            else:
                test_data.append(test_record)
        else:
            skipped_test_examples += 1

        if len(normalized_items) >= 3:
            val_record = _build_eval_record(
                user_id=user_id,
                history_items=normalized_items[:-2],
                target_item=normalized_items[-2],
                item_to_tokens=item_to_tokens,
            )
            if val_record is None:
                skipped_val_examples += 1
                skipped_missing_token += 1
            else:
                val_data.append(val_record)
        else:
            skipped_val_examples += 1

    train_data = build_train_data(item_to_tokens=item_to_tokens, user_to_items=train_user_to_items)
    stats = {
        "strategy": "leave_one_out_train_val_test",
        "num_total_users": int(len(user_to_items)),
        "num_users": int(len(user_to_items)),
        "num_train_users": int(len(train_user_to_items)),
        "num_train_examples": int(len(train_data)),
        "num_val_examples": int(len(val_data)),
        "num_test_examples": int(len(test_data)),
        "skipped_train_examples_insufficient_history": int(skipped_train_examples),
        "skipped_val_examples_insufficient_history": int(skipped_val_examples),
        "skipped_test_examples_insufficient_history": int(skipped_test_examples),
        "skipped_examples_missing_tokens_or_history": int(skipped_missing_token),
    }
    return {
        "train_data": train_data,
        "val_data": val_data,
        "test_data": test_data,
        "stats": stats,
    }


def build_sid_to_pid_mapping(
    item_to_tokens: Dict[str, List[str]],
    user_to_items: Dict[str, List[int]],
) -> Dict[str, List[Dict[str, Union[int, str]]]]:
    item_counter = Counter()
    for items in user_to_items.values():
        item_counter.update(items)

    sid_to_pid: Dict[str, List[Dict[str, Union[int, str]]]] = {}
    for item_id_str, tokens in item_to_tokens.items():
        sid = "".join(tokens)
        sid_to_pid.setdefault(sid, []).append(
            {
                "pid": item_id_str,
                "count": int(item_counter.get(int(item_id_str), 0)),
            }
        )

    for candidates in sid_to_pid.values():
        candidates.sort(key=lambda entry: (-int(entry["count"]), int(entry["pid"])))
    return sid_to_pid


def write_processed_dataset(
    dataset_info: DatasetInfo,
    output_dir: str,
    item_to_tokens: Dict[str, List[str]],
    output_split: Literal["train_only", "train_val_test"] = "train_only",
) -> None:
    user_to_items = load_json(dataset_info.inter_path)
    sid_to_pid = build_sid_to_pid_mapping(item_to_tokens=item_to_tokens, user_to_items=user_to_items)

    save_json(
        item_to_tokens,
        os.path.join(output_dir, f"{dataset_info.dataset_name}.index.json"),
    )
    save_json(
        sid_to_pid,
        os.path.join(output_dir, f"{dataset_info.dataset_name}.sid2pid.json"),
    )
    if output_split == "train_only":
        train_histories = {user: items[:-2] for user, items in user_to_items.items() if len(items) >= 4}
        train_data = build_train_data(item_to_tokens=item_to_tokens, user_to_items=train_histories)
        save_json(train_data, os.path.join(output_dir, "train_data.json"))
        return

    if output_split != "train_val_test":
        raise ValueError(f"Unsupported output_split: {output_split}")

    split_payload = build_train_val_test_datasets(
        item_to_tokens=item_to_tokens,
        user_to_items=user_to_items,
    )
    save_json(split_payload["train_data"], os.path.join(output_dir, "train_data.json"))
    save_json(split_payload["val_data"], os.path.join(output_dir, "val_data.json"))
    save_json(split_payload["test_data"], os.path.join(output_dir, "test_data.json"))
    save_json(split_payload["stats"], os.path.join(output_dir, "split_stats.json"))
