"""LoRA SFT used for AIMED role initialization and low-rate role coverage."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
from PIL import Image
from transformers import get_cosine_schedule_with_warmup

from aimed.core import (
    append_jsonl,
    load_vlm,
    read_jsonl,
    resolve_image,
    to_device,
    write_json,
)


def record_messages(
    record: Dict[str, Any],
    image_path: Path,
    assistant: str | None = None,
) -> List[Dict[str, Any]]:
    content = [
        {"type": "image", "image": str(image_path)},
        {"type": "text", "text": str(record["input"])},
    ]
    messages: List[Dict[str, Any]] = [{"role": "user", "content": content}]
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
    return messages


def supervised_loss(
    model: Any,
    processor: Any,
    record: Dict[str, Any],
    image_path: Path,
    max_length: int,
) -> tuple[torch.Tensor, int]:
    prompt = processor.apply_chat_template(
        record_messages(record, image_path),
        tokenize=False,
        add_generation_prompt=True,
    )
    full = processor.apply_chat_template(
        record_messages(record, image_path, str(record["output"])),
        tokenize=False,
        add_generation_prompt=False,
    )
    image = Image.open(image_path).convert("RGB")
    prompt_inputs = processor(text=[prompt], images=[image], return_tensors="pt")
    inputs = processor(text=[full], images=[image], return_tensors="pt")
    if int(inputs["input_ids"].shape[-1]) > max_length:
        raise ValueError(
            "A supervised example exceeds --max-length; increase the limit "
            "instead of truncating its assistant response."
        )
    prompt_len = int(prompt_inputs["input_ids"].shape[-1])
    inputs = to_device(inputs, model)
    logits = model(**inputs, use_cache=False, return_dict=True).logits[:, :-1, :]
    labels = inputs["input_ids"][:, 1:]
    positions = torch.arange(labels.shape[-1], device=labels.device).unsqueeze(0)
    mask = inputs["attention_mask"][:, 1:].bool() & (positions >= prompt_len - 1)
    token_count = int(mask.sum().detach().cpu())
    if token_count == 0:
        return logits.sum() * 0.0, 0
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    selected = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return -selected[mask].mean(), token_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--init-adapter", default="")
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--quantization", choices=["none", "4bit", "8bit"], default="4bit")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=87160)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = read_jsonl(args.train_data)
    if not rows:
        raise SystemExit("Training data is empty.")
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    schedule = [rows[index % len(rows)] for index in range(args.max_steps)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "mode": "role_aligned_sft",
        "rows": len(rows),
        "steps": len(schedule),
        "seed": args.seed,
        "dry_run": bool(args.dry_run),
    }
    write_json(output_dir / "schedule.json", summary)
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    torch.manual_seed(args.seed)
    model, processor = load_vlm(
        args.model,
        quantization=args.quantization,
        trainable=True,
        adapter_path=args.init_adapter,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    warmup = max(1, int(args.max_steps * args.warmup_ratio))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        warmup,
        max(1, args.max_steps),
    )
    metrics_path = output_dir / "train_metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    started = time.time()
    for step, row in enumerate(schedule, start=1):
        image_path = resolve_image(row, args.image_root)
        loss, tokens = supervised_loss(
            model,
            processor,
            row,
            image_path,
            args.max_length,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        item = {
            "step": step,
            "loss": float(loss.detach().cpu()),
            "tokens": tokens,
            "lr": float(scheduler.get_last_lr()[0]),
            "elapsed_seconds": time.time() - started,
        }
        append_jsonl(metrics_path, item)
        if step == 1 or step % 32 == 0:
            print(f"sft {step}/{args.max_steps} loss={item['loss']:.4f}", flush=True)
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    summary.update(
        final_loss=item["loss"],
        elapsed_seconds=time.time() - started,
        trainable_parameters=sum(parameter.numel() for parameter in parameters),
    )
    write_json(output_dir / "train_summary.json", summary)


if __name__ == "__main__":
    main()
