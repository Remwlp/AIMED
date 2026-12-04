"""Paper-equation implementations that are independent of model architecture."""

from __future__ import annotations

from typing import Dict

import torch


def group_advantages(rewards: torch.Tensor, epsilon: float = 1e-6) -> torch.Tensor:
    """Equation 5: normalize rewards within each rollout group."""
    return (rewards - rewards.mean()) / (
        rewards.std(unbiased=False) + epsilon
    )


def signed_grpo_loss(
    current_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantage: torch.Tensor,
    clip_epsilon: float,
) -> torch.Tensor:
    """Equations 6-7 for one rollout, retaining both advantage signs."""
    ratio = torch.exp(current_log_probs - old_log_probs)
    unclipped = ratio * advantage
    clipped = torch.clamp(
        ratio,
        1.0 - clip_epsilon,
        1.0 + clip_epsilon,
    ) * advantage
    return -torch.minimum(unclipped, clipped).mean()


def advantage_coupling_weights(
    advantages: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Equation 9: convert shared group advantages into OPD weights."""
    return torch.softmax(advantages / max(float(temperature), 1e-6), dim=0)


def trust_region_violation(
    current: torch.Tensor,
    base: torch.Tensor,
    gold_index: int,
    kappa: float,
) -> tuple[torch.Tensor, Dict[str, float]]:
    """Equations 12-16 for one same-post candidate distribution."""
    alternatives = torch.cat([base[:gold_index], base[gold_index + 1 :]])
    gamma = base[gold_index] - alternatives.max()
    protected = float(gamma.detach().cpu()) > 0.0
    budget = kappa * gamma.square() / 2.0
    kl = torch.sum(
        current
        * (
            current.clamp_min(1e-12).log()
            - base.to(current.device).clamp_min(1e-12).log()
        )
    )
    violation = torch.relu(kl - budget.to(kl.device)) if protected else kl * 0.0
    return violation, {
        "base_gold_margin": float(gamma.detach().cpu()),
        "base_correct": float(protected),
        "adaptive_budget": float(budget.detach().cpu()),
        "target_kl": float(kl.detach().cpu()),
        "constraint_violation": float(violation.detach().cpu()),
    }
