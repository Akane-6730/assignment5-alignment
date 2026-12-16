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
        advantages /= stds + advantage_eps
    elif advantage_normalizer == "mean":
        advantages /= means + advantage_eps

    metadata = {
        "mean_reward": raw_rewards.mean().item(),
        "std_reward": raw_rewards.std().item(),
        "max_reward": raw_rewards.max().item(),
        "min_reward": raw_rewards.min().item(),
        "mean_group_std": grouped.std(dim=-1).mean().item(),
    }

    return advantages.reshape(-1), metadata
