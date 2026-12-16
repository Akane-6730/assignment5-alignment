import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase


def tokenize_prompt_and_output(
    prompt_strs: list[str],
    output_strs: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, Tensor]:
    ids = []
    masks = []
    for prompt, output in zip(prompt_strs, output_strs):
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        output_ids = tokenizer.encode(output, add_special_tokens=False)
        ids.append(prompt_ids + output_ids)
        masks.append([False] * len(prompt_ids) + [True] * len(output_ids))

    # Pad the sequences to same length
    max_len = max(len(row) for row in ids)
    ids = [row + [tokenizer.pad_token_id] * (max_len - len(row)) for row in ids]
    masks = [row + [False] * (max_len - len(row)) for row in masks]

    return {
        "input_ids": torch.tensor([row[:-1] for row in ids]), # [t0, t1, ..., t(n-2)]
        "labels": torch.tensor([row[1:] for row in ids]),     # [t1, t2, ..., t(n-1)]
        "response_mask": torch.tensor([row[1:] for row in masks])
    }
