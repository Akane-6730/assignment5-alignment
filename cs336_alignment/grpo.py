from typing import Callable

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
