"""Single-generation AIMED inference with no teacher, scorer, cards, or reranking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from aimed.core import (
    append_jsonl,
    generate,
    load_m2sag,
    load_vlm,
    resolve_image,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--split-tsv", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-examples", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--quantization", choices=["none", "4bit", "8bit"], default="4bit")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
        raise SystemExit("Invalid shard configuration.")
    rows = load_m2sag(args.split_tsv)
    rows = rows[args.shard_index :: args.num_shards]
    if args.max_examples > 0:
        rows = rows[: args.max_examples]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(json.dumps({"rows": len(rows), "output": str(output)}, indent=2))
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    model, processor = load_vlm(
        args.model,
        quantization=args.quantization,
        trainable=False,
        adapter_path=args.adapter,
    )
    output.unlink(missing_ok=True)
    for index, row in enumerate(rows, start=1):
        image_path = resolve_image(row, args.image_root)
        prediction, _ = generate(
            model,
            processor,
            row,
            image_path,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )
        append_jsonl(
            output,
            {
                "id": row["id"],
                "prediction": prediction,
            },
        )
        if index == 1 or index % 32 == 0:
            print(f"inference {index}/{len(rows)}", flush=True)
    write_json(
        output.with_suffix(".summary.json"),
        {
            "rows": len(rows),
            "generation": "single_direct_greedy",
            "max_new_tokens": args.max_new_tokens,
            "teacher": False,
            "scorer": False,
            "candidate_cards": False,
            "reranking": False,
        },
    )


if __name__ == "__main__":
    main()
