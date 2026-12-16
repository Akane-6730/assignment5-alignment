import torch
from transformers import PreTrainedModel


def get_response_log_probs(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    return_token_entropy: bool,
) -> dict[str, torch.Tensor]:
    outputs = model(input_ids) # [batch_size, seq_len, vocab_size]
    logits = outputs.logits
    vocab_log_probs = logits.log_softmax(dim=-1) # log p(v)
    log_probs = vocab_log_probs.gather(dim=-1, index=labels.unsqueeze(dim=-1)).squeeze(dim=-1) # [batch_size, seq_len]

    if return_token_entropy:
        vocab_probs = vocab_log_probs.exp() # p(v)
        token_entropy = -(vocab_log_probs * vocab_probs).sum(dim=-1)
        return { "log_probs": log_probs, "token_entropy": token_entropy }

    return { "log_probs": log_probs }
