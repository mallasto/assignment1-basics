import torch


def log_sum_exp(x, dim=-1):
    m = x.max(dim=dim, keepdim=True).values
    return m.squeeze(dim) + torch.log(torch.exp(x - m).sum(dim=dim))


def log_softmax(correct_token, logits):
    target_logits = logits.gather(-1, correct_token.unsqueeze(-1)).squeeze(-1)
    return target_logits - log_sum_exp(logits, dim=-1)


def cross_entropy(correct_token: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    # correct token is indices of logits list,
    # logits is (..., seq_len, vocab_len)

    return -log_softmax(correct_token, logits).mean()


def perplexity_per_sequence(
    correct_token: torch.Tensor, logits: torch.Tensor
) -> torch.Tensor:
    # correct token is indices of logits list,
    # logits is (..., seq_len, vocab_len)

    return torch.exp(-log_softmax(correct_token, logits).mean(dim=-1))
