"""Shared data, prompting, model, and scoring utilities for AIMED."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
from PIL import Image


FIELDS = ("TARGET", "AUDIENCE_READING", "BITE", "CLUES")
FIELD_RE = {
    name: re.compile(rf"(?im)^[^\S\n]*{name}[^\S\n]*:[^\S\n]*(.*?)[^\S\n]*$")
    for name in FIELDS
}


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: str | Path, value: Any) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def append_jsonl(path: str | Path, value: Dict[str, Any]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + "\n")


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def extract_field(output: str, field: str) -> str:
    match = FIELD_RE[field].search(output or "")
    return match.group(1).strip() if match else ""


def valid_output(output: str) -> bool:
    lines = (output or "").strip().splitlines()
    if len(lines) != len(FIELDS):
        return False
    for field, line in zip(FIELDS, lines):
        match = FIELD_RE[field].fullmatch(line)
        if not match or not match.group(1).strip():
            return False
    return True


def prompt_text(row: Dict[str, Any], privileged_target: str = "") -> str:
    privilege = ""
    if privileged_target:
        privilege = (
            "\nTraining-only privileged information: the correct mocked target is "
            f"{privileged_target}. Use it to predict the interpretation tokens.\n"
        )
    return (
        "Recover who or what is mocked and the implied meaning of this sarcastic "
        "image-text post. Keep every field concise and target-centered. Do not invent "
        "unsupported entities.\n"
        "Use exactly this format:\n"
        "TARGET: <who or what is mocked>\n"
        "AUDIENCE_READING: <what readers infer beyond the literal wording>\n"
        "BITE: <what criticism lands on the target>\n"
        "CLUES: <short visual and textual evidence>\n"
        f"{privilege}\n"
        f"Utterance: {row['text']}\n"
    )


def resolve_image(row: Dict[str, Any], image_root: str | Path) -> Path:
    image_id = str(row.get("image_id") or row.get("pid") or "")
    if not image_id:
        match = re.search(r"(\d+)(?:\.[^.]+)?$", str(row.get("image", "")))
        image_id = match.group(1) if match else ""
    root = Path(image_root)
    candidates = [
        root / f"{image_id}.jpg",
        root / "image" / f"{image_id}.jpg",
        root / "images" / f"{image_id}.jpg",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Image {image_id}.jpg was not found under {root}. "
        "Set --image-root to the official M2SaG image directory or dataset root."
    )


def load_m2sag(
    split_tsv: str | Path,
    annotation_path: str | Path | None = None,
) -> List[Dict[str, Any]]:
    split = Path(split_tsv).stem
    annotations = {}
    if annotation_path:
        annotations = {
            str(row["id"]): row for row in read_jsonl(annotation_path)
        }
    rows: List[Dict[str, Any]] = []
    with Path(split_tsv).open(encoding="utf-8", newline="") as handle:
        for source in csv.DictReader(handle, delimiter="\t"):
            pid = str(source["pid"])
            row_id = f"m2sag_{split}_{pid}"
            row = {
                "id": row_id,
                "image_id": pid,
                "text": source["text"],
                "gold_target": source["target_of_sarcasm"] if annotation_path else source.get("target_of_sarcasm", ""),
            }
            if row_id in annotations:
                row.update(annotations[row_id])
            rows.append(row)
    return rows


def candidate_aliases(row: Dict[str, Any]) -> List[str]:
    aliases: List[str] = []
    seen = set()
    for candidate in row.get("candidates", []):
        values = [candidate.get("text", ""), *(candidate.get("aliases") or [])]
        for value in values:
            key = normalize(value)
            if key and key not in seen:
                aliases.append(str(value).strip())
                seen.add(key)
    return aliases


def candidate_texts(row: Dict[str, Any]) -> List[str]:
    values = []
    for candidate in row.get("candidates", []):
        aliases = [str(item).strip() for item in candidate.get("aliases", []) if str(item).strip()]
        text = str(candidate.get("text") or (aliases[0] if aliases else "")).strip()
        if text:
            values.append(text)
    return values


def gold_candidate_index(row: Dict[str, Any]) -> int:
    candidates = row.get("candidates", [])
    for index, candidate in enumerate(candidates):
        if candidate.get("is_gold"):
            return index
    return int(row.get("gold_candidate_index", 0))


def mask_candidate_mentions(output: str, aliases: Sequence[str]) -> str:
    rationale = FIELD_RE["TARGET"].sub("", output or "")
    ordered = sorted(
        {item.strip() for item in aliases if normalize(item)},
        key=lambda item: len(normalize(item)),
        reverse=True,
    )
    for alias in ordered:
        tokens = re.findall(r"[a-z0-9]+", normalize(alias))
        if not tokens:
            continue
        pattern = r"[\W_]+".join(re.escape(token) for token in tokens)
        rationale = re.sub(
            rf"(?<![A-Za-z0-9]){pattern}(?:['\u2019]s)?(?![A-Za-z0-9])",
            "[TARGET]",
            rationale,
            flags=re.IGNORECASE,
        )
    return " ".join(rationale.split())


class FrozenBindingScorer:
    """Frozen same-post scorer q_phi used by the two-view reward."""

    def __init__(self, model_name_or_path: str, temperature: float = 0.07):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(
            model_name_or_path,
            device="cpu",
        )
        self.temperature = max(float(temperature), 1e-6)

    def margin(self, query: str, candidates: Sequence[str], gold_index: int) -> float:
        if not query.strip() or len(candidates) < 2:
            return -1.0
        embeddings = self.model.encode(
            [query, *candidates],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        scores = np.asarray(embeddings[1:] @ embeddings[0], dtype=np.float64)
        log_q = scores / self.temperature
        alternatives = np.delete(log_q, gold_index)
        return float(log_q[gold_index] - alternatives.max())

    def reward(self, row: Dict[str, Any], output: str, alpha: float) -> Dict[str, Any]:
        candidates = candidate_texts(row)
        gold = gold_candidate_index(row)
        if not valid_output(output) or len(candidates) < 2 or not 0 <= gold < len(candidates):
            return {"valid": False, "reward": 0.0, "target_margin": 0.0, "rationale_margin": 0.0}
        target_query = extract_field(output, "TARGET")
        rationale_query = mask_candidate_mentions(output, candidate_aliases(row))
        target_margin = self.margin(target_query, candidates, gold)
        rationale_margin = self.margin(rationale_query, candidates, gold)
        return {
            "valid": True,
            "reward": float(rationale_margin + alpha * target_margin),
            "target_margin": target_margin,
            "rationale_margin": rationale_margin,
            "masked_rationale": rationale_query,
        }


def quantization_config(kind: str) -> Any:
    from transformers import BitsAndBytesConfig

    if kind == "4bit":
        return BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    if kind == "8bit":
        return BitsAndBytesConfig(load_in_8bit=True)
    return None


def load_vlm(
    model_name_or_path: str,
    *,
    quantization: str,
    trainable: bool,
    adapter_path: str = "",
    lora_rank: int = 8,
    lora_alpha: int = 16,
) -> tuple[Any, Any]:
    from peft import (
        LoraConfig,
        PeftModel,
        get_peft_model,
        prepare_model_for_kbit_training,
    )
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name_or_path, trust_remote_code=True)
    qconf = quantization_config(quantization)
    kwargs: Dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
        "low_cpu_mem_usage": True,
    }
    if qconf is not None:
        kwargs["quantization_config"] = qconf
        kwargs["device_map"] = {"": 0}
    model = AutoModelForImageTextToText.from_pretrained(model_name_or_path, **kwargs)
    model.config.use_cache = False
    if trainable:
        if qconf is not None:
            model = prepare_model_for_kbit_training(
                model,
                use_gradient_checkpointing=True,
            )
        else:
            model.gradient_checkpointing_enable()
            model.to("cuda")
        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=True)
        else:
            model = get_peft_model(
                model,
                LoraConfig(
                    r=lora_rank,
                    lora_alpha=lora_alpha,
                    lora_dropout=0.05,
                    target_modules=[
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "o_proj",
                        "gate_proj",
                        "up_proj",
                        "down_proj",
                    ],
                    task_type="CAUSAL_LM",
                ),
            )
        model.train()
    else:
        if adapter_path:
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        if qconf is None:
            model.to("cuda")
    return model, processor


def model_device(model: Any) -> torch.device:
    return next(model.parameters()).device


def messages(
    row: Dict[str, Any],
    image_path: Path,
    *,
    privileged_target: str = "",
) -> List[Dict[str, Any]]:
    content = [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": prompt_text(row, privileged_target)},
    ]
    return [{"role": "user", "content": content}]


def prepare_inputs(
    processor: Any,
    row: Dict[str, Any],
    image_path: Path,
    *,
    privileged_target: str = "",
) -> tuple[Dict[str, Any], int]:
    prompt = processor.apply_chat_template(
        messages(row, image_path, privileged_target=privileged_target),
        tokenize=False,
        add_generation_prompt=True,
    )
    image = Image.open(image_path).convert("RGB")
    prompt_inputs = processor(text=[prompt], images=[image], return_tensors="pt")
    return prompt_inputs, int(prompt_inputs["input_ids"].shape[-1])


def to_device(inputs: Dict[str, Any], model: Any) -> Dict[str, Any]:
    device = model_device(model)
    return {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }


def response_view(
    model: Any,
    processor: Any,
    row: Dict[str, Any],
    image_path: Path,
    output: torch.Tensor,
    *,
    privileged_target: str = "",
) -> tuple[torch.Tensor, torch.Tensor]:
    inputs, prompt_len = prepare_inputs(
        processor,
        row,
        image_path,
        privileged_target=privileged_target,
    )
    # Preserve the exact rollout, including a sampled stop token.
    tokens = output.reshape(1, -1).to(inputs["input_ids"])
    inputs["input_ids"] = torch.cat((inputs["input_ids"], tokens), dim=1)
    for key in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if key in inputs:
            fill = 1 if key == "attention_mask" else 0
            tail = inputs[key].new_full(tokens.shape, fill)
            inputs[key] = torch.cat((inputs[key], tail), dim=1)
    inputs = to_device(inputs, model)
    logits = model(**inputs, use_cache=False, return_dict=True).logits[:, :-1, :]
    labels = inputs["input_ids"][:, 1:]
    start = max(0, prompt_len - 1)
    mask = inputs["attention_mask"][:, 1:].bool()
    positions = torch.arange(labels.shape[-1], device=labels.device).unsqueeze(0)
    mask &= positions >= start
    selected_logits = logits[mask]
    selected_labels = labels[mask]
    if selected_labels.numel() == 0:
        raise RuntimeError("No response tokens found after the multimodal prompt.")
    return selected_logits, selected_labels


def sampled_token_log_probs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    vocab = logits.shape[-1]
    labels = labels.clamp_max(vocab - 1)
    return torch.log_softmax(logits.float(), dim=-1).gather(
        -1, labels.unsqueeze(-1)
    ).squeeze(-1)


def forced_target_mean_logp(
    model: Any,
    processor: Any,
    row: Dict[str, Any],
    image_path: Path,
    candidate: str,
) -> torch.Tensor:
    encode = processor.tokenizer.encode
    prefix = encode("TARGET:", add_special_tokens=False)
    name = encode(" " + candidate.strip(), add_special_tokens=False)
    tokens = torch.tensor(prefix + name, dtype=torch.long)
    logits, labels = response_view(model, processor, row, image_path, tokens)
    return sampled_token_log_probs(logits[len(prefix):], labels[len(prefix):]).mean()


@torch.no_grad()
def generate(
    model: Any,
    processor: Any,
    row: Dict[str, Any],
    image_path: Path,
    *,
    max_new_tokens: int,
    do_sample: bool,
    temperature: float = 1.0,
    top_p: float = 1.0,
) -> tuple[str, torch.Tensor]:
    inputs, prompt_len = prepare_inputs(processor, row, image_path)
    inputs = to_device(inputs, model)
    kwargs: Dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "use_cache": True,
        "pad_token_id": getattr(processor.tokenizer, "eos_token_id", None),
    }
    if do_sample:
        kwargs.update(temperature=temperature, top_p=top_p, top_k=0, repetition_penalty=1.0)
    sequence = model.generate(**inputs, **kwargs)[0]
    tokens = sequence[prompt_len:].detach().cpu()
    return processor.decode(tokens, skip_special_tokens=True).strip(), tokens
