"""Joint AIMED training: two-view reward, Signed GRPO, OPD, and trust region."""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, List

import torch
import torch.nn.functional as F
from transformers import get_cosine_schedule_with_warmup

from aimed.core import (
    FrozenBindingScorer,
    append_jsonl,
    candidate_texts,
    forced_target_mean_logp,
    generate,
    load_m2sag,
    load_vlm,
    read_jsonl,
    resolve_image,
    response_view,
    sampled_token_log_probs,
    valid_output,
    write_json,
)
from aimed.objectives import (
    advantage_coupling_weights,
    group_advantages,
    signed_grpo_loss,
    trust_region_violation,
)


def candidate_distribution(
    model: Any,
    processor: Any,
    row: Dict[str, Any],
    image_path: Path,
    temperature: float,
) -> torch.Tensor:
    scores = torch.stack(
        [
            forced_target_mean_logp(model, processor, row, image_path, candidate)
            for candidate in candidate_texts(row)
        ]
    )
    return torch.softmax(scores / max(temperature, 1e-6), dim=0)


def trust_region_replay_backward(
    model: Any,
    processor: Any,
    row: Dict[str, Any],
    image_path: Path,
    base: torch.Tensor,
    gold_index: int,
    dual: float,
    args: argparse.Namespace,
) -> tuple[float, Dict[str, float]]:
    """Apply the exact trust gradient without retaining all candidate graphs."""

    candidates = candidate_texts(row)
    with torch.no_grad():
        score_values = torch.stack(
            [
                forced_target_mean_logp(
                    model,
                    processor,
                    row,
                    image_path,
                    candidate,
                )
                for candidate in candidates
            ]
        )
    score_leaf = score_values.detach().requires_grad_(True)
    current = torch.softmax(
        score_leaf / max(args.target_distribution_temperature, 1e-6),
        dim=0,
    )
    violation, metrics = trust_region_violation(
        current,
        base.to(current.device),
        gold_index,
        args.trust_kappa,
    )
    trust_objective = dual * (violation - args.trust_slack)
    score_gradient = torch.autograd.grad(
        trust_objective,
        score_leaf,
        allow_unused=True,
    )[0]
    if score_gradient is not None:
        for candidate, gradient in zip(candidates, score_gradient.detach()):
            if float(gradient.abs().cpu()) == 0.0:
                continue
            score = forced_target_mean_logp(
                model,
                processor,
                row,
                image_path,
                candidate,
            )
            (score * gradient.to(score.device)).backward()
    return float(trust_objective.detach().cpu()), metrics


@torch.no_grad()
def precompute_base_distributions(
    rows: List[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, torch.Tensor]:
    reference, processor = load_vlm(
        args.student_model,
        quantization=args.reference_quantization,
        trainable=False,
        adapter_path=args.init_adapter,
    )
    cache: Dict[str, torch.Tensor] = {}
    for index, row in enumerate(rows, start=1):
        image_path = resolve_image(row, args.image_root)
        cache[row["id"]] = candidate_distribution(
            reference,
            processor,
            row,
            image_path,
            args.target_distribution_temperature,
        ).detach().cpu()
        if index % 32 == 0:
            print(f"reference cache {index}/{len(rows)}", flush=True)
    del reference, processor
    gc.collect()
    torch.cuda.empty_cache()
    return cache


def teacher_kl(
    student_logits: torch.Tensor,
    student_labels: torch.Tensor,
    teacher: Any,
    teacher_processor: Any,
    row: Dict[str, Any],
    image_path: Path,
    output: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    with torch.no_grad():
        teacher_logits, teacher_labels = response_view(
            teacher,
            teacher_processor,
            row,
            image_path,
            output,
            privileged_target=str(row["gold_target"]),
        )
    if (
        student_labels.shape != teacher_labels.shape
        or not torch.equal(student_labels.cpu(), teacher_labels.cpu())
    ):
        raise RuntimeError(
            "Teacher and student response tokens differ. AIMED requires a shared tokenizer."
        )
    vocab = min(student_logits.shape[-1], teacher_logits.shape[-1])
    temp = max(float(temperature), 1e-6)
    student_log_probs = torch.log_softmax(student_logits[:, :vocab].float() / temp, dim=-1)
    teacher_probs = torch.softmax(
        teacher_logits[:, :vocab].to(student_logits.device).float() / temp,
        dim=-1,
    )
    return (
        F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
        * temp
        * temp
    ).mean()


def sample_valid_group(
    student: Any,
    processor: Any,
    scorer: FrozenBindingScorer,
    row: Dict[str, Any],
    image_path: Path,
    args: argparse.Namespace,
) -> tuple[List[torch.Tensor], List[Dict[str, Any]]]:
    outputs: List[torch.Tensor] = []
    rewards: List[Dict[str, Any]] = []
    attempts = 0
    while len(outputs) < args.group_size and attempts < args.max_rollout_attempts:
        attempts += 1
        output, tokens = generate(
            student,
            processor,
            row,
            image_path,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=args.rollout_temperature,
            top_p=args.top_p,
        )
        reward = scorer.reward(row, output, args.target_reward_weight)
        if reward["valid"] and valid_output(output):
            outputs.append(tokens)
            rewards.append(reward)
    if len(outputs) != args.group_size:
        raise RuntimeError(
            f"Could not sample {args.group_size} valid outputs for {row['id']} "
            f"within {args.max_rollout_attempts} attempts."
        )
    return outputs, rewards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student-model", required=True)
    parser.add_argument("--teacher-model", required=True)
    parser.add_argument("--scorer-model", required=True)
    parser.add_argument("--train-tsv", required=True)
    parser.add_argument("--candidate-annotations", required=True)
    parser.add_argument("--image-root", required=True)
    parser.add_argument("--init-adapter", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-samples", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--max-rollout-attempts", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--rollout-temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--learning-rate", type=float, default=5e-7)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--target-reward-weight", type=float, default=1.0)
    parser.add_argument("--scorer-temperature", type=float, default=0.07)
    parser.add_argument("--opd-weight", type=float, default=1.0)
    parser.add_argument("--opd-temperature", type=float, default=1.0)
    parser.add_argument("--advantage-temperature", type=float, default=1.0)
    parser.add_argument("--target-distribution-temperature", type=float, default=1.0)
    parser.add_argument("--trust-kappa", type=float, default=0.5)
    parser.add_argument("--trust-slack", type=float, default=0.0)
    parser.add_argument("--dual-learning-rate", type=float, default=0.1)
    parser.add_argument("--dual-init", type=float, default=1.0)
    parser.add_argument("--student-quantization", choices=["none", "4bit", "8bit"], default="4bit")
    parser.add_argument("--teacher-quantization", choices=["none", "4bit", "8bit"], default="4bit")
    parser.add_argument("--reference-quantization", choices=["none", "4bit", "8bit"], default="4bit")
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--lora-alpha", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7823)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotations = read_jsonl(args.candidate_annotations)
    rows = load_m2sag(args.train_tsv, args.candidate_annotations)
    rows = [row for row in rows if len(candidate_texts(row)) >= 2]
    if not rows:
        raise SystemExit("No M2SaG rows have at least two annotated same-post candidates.")
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    rows = rows[: min(args.max_samples, len(rows))]
    schedule = [rows[index % len(rows)] for index in range(args.max_steps)]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **vars(args),
        "annotated_rows": len(annotations),
        "eligible_rows": len(rows),
        "objective": "signed_grpo_plus_advantage_coupled_opd_plus_margin_adaptive_trust_region",
    }
    write_json(output_dir / "config.json", config)
    if args.dry_run:
        print(json.dumps(config, indent=2))
        return
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    unique_rows = list({row["id"]: row for row in schedule}.values())
    base_cache = precompute_base_distributions(unique_rows, args)
    scorer = FrozenBindingScorer(args.scorer_model, args.scorer_temperature)
    student, student_processor = load_vlm(
        args.student_model,
        quantization=args.student_quantization,
        trainable=True,
        adapter_path=args.init_adapter,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    teacher, teacher_processor = load_vlm(
        args.teacher_model,
        quantization=args.teacher_quantization,
        trainable=False,
    )
    if student_processor.tokenizer.get_vocab() != teacher_processor.tokenizer.get_vocab():
        raise RuntimeError("AIMED OPD requires identical token-to-ID mappings.")

    parameters = [parameter for parameter in student.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        max(1, int(args.max_steps * args.warmup_ratio)),
        max(1, args.max_steps),
    )
    dual = float(args.dual_init)
    metrics_path = output_dir / "train_metrics.jsonl"
    metrics_path.unlink(missing_ok=True)
    started = time.time()
    for step, row in enumerate(schedule, start=1):
        image_path = resolve_image(row, args.image_root)
        student.eval()
        outputs, reward_blocks = sample_valid_group(
            student,
            student_processor,
            scorer,
            row,
            image_path,
            args,
        )
        rewards = torch.tensor(
            [item["reward"] for item in reward_blocks],
            dtype=torch.float32,
        )
        advantages = group_advantages(rewards)
        opd_weights = advantage_coupling_weights(
            advantages,
            args.advantage_temperature,
        )

        old_log_probs: List[torch.Tensor] = []
        with torch.no_grad():
            for output in outputs:
                logits, labels = response_view(
                    student,
                    student_processor,
                    row,
                    image_path,
                    output,
                )
                old_log_probs.append(sampled_token_log_probs(logits, labels).detach())

        # Keep dropout disabled so p_old and p_theta differ only through the
        # optimization update, while retaining gradients through p_theta.
        student.eval()
        gold_index = next(
            index
            for index, candidate in enumerate(row["candidates"])
            if candidate.get("is_gold")
        )
        trust_loss_value, trust_metrics = trust_region_replay_backward(
            student,
            student_processor,
            row,
            image_path,
            base_cache[row["id"]],
            gold_index,
            dual,
            args,
        )

        grpo_values: List[float] = []
        opd_values: List[float] = []
        for sample_index, (output, advantage, old_logp) in enumerate(
            zip(outputs, advantages, old_log_probs)
        ):
            logits, labels = response_view(
                student,
                student_processor,
                row,
                image_path,
                output,
            )
            current_logp = sampled_token_log_probs(logits, labels)
            adv = advantage.to(current_logp.device)
            sample_grpo = signed_grpo_loss(
                current_logp,
                old_logp.to(current_logp.device),
                adv,
                args.clip_epsilon,
            )
            sample_opd = teacher_kl(
                logits,
                labels,
                teacher,
                teacher_processor,
                row,
                image_path,
                output,
                args.opd_temperature,
            )
            sample_loss = (
                sample_grpo / args.group_size
                + args.opd_weight
                * opd_weights[sample_index].to(sample_opd.device)
                * sample_opd
            )
            sample_loss.backward()
            grpo_values.append(float(sample_grpo.detach().cpu()))
            opd_values.append(float(sample_opd.detach().cpu()))

        grpo_loss_value = sum(grpo_values) / len(grpo_values)
        opd_loss_value = sum(
            float(weight) * value
            for weight, value in zip(opd_weights, opd_values)
        )
        loss_value = (
            grpo_loss_value
            + args.opd_weight * opd_loss_value
            + trust_loss_value
        )
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)
        dual = max(
            0.0,
            dual
            + args.dual_learning_rate
            * (trust_metrics["constraint_violation"] - args.trust_slack),
        )
        item = {
            "step": step,
            "id": row["id"],
            "loss": loss_value,
            "grpo_loss": grpo_loss_value,
            "opd_loss": opd_loss_value,
            "trust_loss": trust_loss_value,
            "reward_mean": float(rewards.mean()),
            "reward_std": float(rewards.std(unbiased=False)),
            "target_margin_mean": sum(item["target_margin"] for item in reward_blocks) / len(reward_blocks),
            "rationale_margin_mean": sum(item["rationale_margin"] for item in reward_blocks) / len(reward_blocks),
            "dual": dual,
            "lr": float(scheduler.get_last_lr()[0]),
            "elapsed_seconds": time.time() - started,
            **trust_metrics,
        }
        append_jsonl(metrics_path, item)
        print(
            f"aimed {step}/{args.max_steps} reward={item['reward_mean']:.4f} "
            f"grpo={item['grpo_loss']:.4f} opd={item['opd_loss']:.4f} "
            f"constraint={item['constraint_violation']:.6f}",
            flush=True,
        )
    student.save_pretrained(output_dir)
    student_processor.save_pretrained(output_dir)
    write_json(
        output_dir / "train_summary.json",
        {
            "status": "complete",
            "steps": args.max_steps,
            "final_dual": dual,
            "elapsed_seconds": time.time() - started,
            "single_student_at_inference": True,
        },
    )


if __name__ == "__main__":
    main()
