from typing import Callable, Literal

import torch


def compute_rollout_rewards(
    reward_fn: Callable[[str, str], dict[str, float]],
    rollout_responses: list[str],
    repeated_ground_truths: list[str],
) -> tuple[torch.Tensor, dict[str, float]]:
    rewards = []
    for response, ground_truth in zip(rollout_responses, repeated_ground_truths):
        rewards.append(reward_fn(response, ground_truth))

    raw_rewards = torch.tensor([reward["reward"] for reward in rewards])
    raw_format_rewards = torch.tensor([reward["format_reward"] for reward in rewards])
    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "mean_format_reward": raw_format_rewards.mean().item(),
    }

    return raw_rewards, metadata


def compute_group_normalized_rewards(
    raw_rewards: torch.Tensor,
    group_size: int,
    baseline: Literal["mean", "none"] = "mean",
    advantage_eps: float = 1e-6,
    advantage_normalizer: Literal["std", "none", "mean"] = "std",
):
    grouped = raw_rewards.reshape(-1, group_size)
    means = grouped.mean(dim=-1, keepdim=True)

    advantages = grouped - means if baseline == "mean" else grouped

    if advantage_normalizer == "std":
        stds = grouped.std(dim=-1, keepdim=True)
        advantages = advantages / (stds + advantage_eps)
    elif advantage_normalizer == "mean":
        advantages = advantages / (means + advantage_eps)

    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "std_reward": raw_rewards.std().item(),
        "max_reward": raw_rewards.max().item(),
        "min_reward": raw_rewards.min().item(),
        "mean_group_std": grouped.std(dim=-1).mean().item(),
    }

    return advantages.reshape(-1), metadata


def compute_policy_gradient_loss(
    raw_rewards_or_advantages: torch.Tensor,
    policy_log_probs: torch.Tensor,
    importance_reweighting_method: Literal["none", "noclip", "grpo", "gspo"] = "none",
    old_log_probs: torch.Tensor | None = None,
    cliprange: float | None = None,
    response_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    metadata = {}
    if importance_reweighting_method == "none":
        loss = -policy_log_probs * raw_rewards_or_advantages.reshape(-1, 1)
        return loss, metadata


def aggregate_loss_across_microbatch(
    per_token_policy_gradient_loss: torch.Tensor,  # [batch_size, seq_len]
    mask: torch.Tensor,  # [batch_size, seq_len]
    loss_normalization: Literal["sequence", "constant"] = "sequence",
    normalization_constant: int | None = None,
) -> torch.Tensor:
    masked_loss = per_token_policy_gradient_loss * mask

    if loss_normalization == "sequence":
        lens = mask.sum(dim=-1)  # [batch_size]
        seq_loss = masked_loss.sum(dim=-1)  # [batch_size]
        return (seq_loss / lens).mean()

    return masked_loss.sum() / normalization_constant
