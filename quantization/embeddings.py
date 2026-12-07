import html
import re
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer, T5EncoderModel

from .dataset import load_json


def clean_text(raw_text):
    if isinstance(raw_text, list):
        cleaned_text = " ".join(clean_text(x).rstrip(".") for x in raw_text if x is not None)
    else:
        if isinstance(raw_text, dict):
            cleaned_text = str(raw_text)[1:-1].strip()
        else:
            cleaned_text = str(raw_text or "").strip()
        cleaned_text = html.unescape(cleaned_text)
        cleaned_text = re.sub(r"</?\w+[^>]*>", "", cleaned_text)
        cleaned_text = re.sub(r'["\n\r]*', "", cleaned_text)
    cleaned_text = cleaned_text.strip()
    if not cleaned_text:
        return ""
    if not cleaned_text.endswith("."):
        cleaned_text = cleaned_text.rstrip(".") + "."
    if len(cleaned_text) >= 2000:
        return ""
    return cleaned_text


def load_item_texts(item_path: str, text_fields: Sequence[str]) -> List[Tuple[int, List[str]]]:
    item2feature = load_json(item_path)
    item_text_list = []
    for item_id_str, data in item2feature.items():
        fields = []
        for field in text_fields:
            if field in data:
                value = clean_text(data[field])
                if value:
                    fields.append(value)
        item_text_list.append((int(item_id_str), fields))
    item_text_list.sort(key=lambda x: x[0])
    return item_text_list


def mean_pool_hidden(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    masked = last_hidden_state * attention_mask.unsqueeze(-1)
    denom = attention_mask.sum(dim=-1, keepdim=True).clamp_min(1)
    return masked.sum(dim=1) / denom


def load_encoder_model(model_name_or_path: str):
    config = AutoConfig.from_pretrained(model_name_or_path)
    if config.model_type == "t5":
        return T5EncoderModel.from_pretrained(model_name_or_path)
    return AutoModel.from_pretrained(model_name_or_path)


def generate_embeddings(
    item_path: str,
    model_name_or_path: str,
    device: str = "cpu",
    batch_size: int = 16,
    max_length: int = 512,
    text_fields: Sequence[str] = ("title", "description"),
) -> np.ndarray:
    item_texts = load_item_texts(item_path=item_path, text_fields=text_fields)
    if not item_texts:
        raise ValueError(f"No item texts found in {item_path}")

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = load_encoder_model(model_name_or_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    model = model.to(device)
    model.eval()

    max_item_id = max(item_id for item_id, _ in item_texts)
    ordered_texts = [[] for _ in range(max_item_id + 1)]
    for item_id, fields in item_texts:
        ordered_texts[item_id] = fields if fields else [""]
    if any(len(fields) == 0 for fields in ordered_texts):
        raise ValueError("Item IDs must be contiguous from 0..N-1 for embedding generation.")

    outputs = []
    with torch.no_grad():
        for start in tqdm(
            range(0, len(ordered_texts), batch_size),
            desc="Embedding items",
            total=(len(ordered_texts) + batch_size - 1) // batch_size,
        ):
            batch_fields = ordered_texts[start : start + batch_size]
            num_field_slots = max(len(fields) for fields in batch_fields)
            padded_fields = []
            for fields in batch_fields:
                if len(fields) < num_field_slots:
                    fields = list(fields) + [""] * (num_field_slots - len(fields))
                padded_fields.append(fields)

            field_embeddings = []
            for field_texts in zip(*padded_fields):
                encoded = tokenizer(
                    list(field_texts),
                    max_length=max_length,
                    truncation=True,
                    padding=True,
                    return_tensors="pt",
                ).to(device)
                model_out = model(
                    input_ids=encoded.input_ids,
                    attention_mask=encoded.attention_mask,
                )
                pooled = mean_pool_hidden(
                    last_hidden_state=model_out.last_hidden_state,
                    attention_mask=encoded.attention_mask,
                )
                field_embeddings.append(pooled.cpu())

            batch_embedding = torch.stack(field_embeddings, dim=0).mean(dim=0)
            outputs.append(batch_embedding)

    return torch.cat(outputs, dim=0).numpy().astype(np.float32, copy=False)
