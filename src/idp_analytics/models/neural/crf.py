"""Pure-PyTorch linear-chain CRF with numerically stable forward & Viterbi decoding."""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearChainCRF(nn.Module):
    """Batch-first linear-chain Conditional Random Field for sequence tagging."""

    def __init__(self, num_tags: int) -> None:
        super().__init__()
        if num_tags <= 0:
            raise ValueError(f"num_tags must be positive, got {num_tags}")
        self.num_tags = num_tags
        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        # transitions[i, j] = score of transitioning from tag i (t-1) to tag j (t)
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _compute_log_partition(self, emissions: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute log Z(x) in log-space via the forward algorithm."""
        seq_len = emissions.shape[1]
        # (B, C)
        alpha = self.start_transitions.unsqueeze(0) + emissions[:, 0]

        for t in range(1, seq_len):
            emit_t = emissions[:, t].unsqueeze(1)  # (B, 1, C)
            scores = alpha.unsqueeze(2) + self.transitions.unsqueeze(0) + emit_t  # (B, C, C)
            next_alpha = torch.logsumexp(scores, dim=1)  # (B, C)
            step_mask = mask[:, t].unsqueeze(1)
            alpha = torch.where(step_mask, next_alpha, alpha)

        alpha = alpha + self.end_transitions.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)  # (B,)

    def _compute_gold_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unnormalized score of the gold tag sequence."""
        batch_size, seq_len = tags.shape
        batch_idx = torch.arange(batch_size, device=emissions.device)

        first_tags = tags[:, 0]
        score = self.start_transitions[first_tags] + emissions[batch_idx, 0, first_tags]

        for t in range(1, seq_len):
            prev_tags = tags[:, t - 1]
            curr_tags = tags[:, t]
            step_score = self.transitions[prev_tags, curr_tags] + emissions[batch_idx, t, curr_tags]
            score = score + torch.where(mask[:, t], step_score, torch.zeros_like(step_score))

        lengths = mask.long().sum(dim=1)
        last_idx = (lengths - 1).clamp(min=0)
        last_tags = tags[batch_idx, last_idx]
        score = score + self.end_transitions[last_tags]
        return score

    def neg_log_likelihood(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute negative log-likelihood loss `-log P(tags | emissions)`.

        Safely clamps padded tag indices (such as `-100`) to `0` under `~mask` so
        padding never triggers out-of-bounds indexing.
        """
        mask_bool = torch.ones_like(tags, dtype=torch.bool) if mask is None else mask.bool()

        # Clamp and mask padded tag positions before indexing transitions/emissions
        safe_tags = torch.where(mask_bool, tags.clamp(min=0, max=self.num_tags - 1), 0)

        log_z = self._compute_log_partition(emissions, mask_bool)
        gold_score = self._compute_gold_score(emissions, safe_tags, mask_bool)
        nll = log_z - gold_score  # (B,)

        # Zero out any completely empty sequence edge case
        valid_seq = mask_bool[:, 0]
        nll = torch.where(valid_seq, nll, torch.zeros_like(nll))

        if reduction == "none":
            return nll
        if reduction == "sum":
            return nll.sum()
        if reduction == "token_mean":
            return nll.sum() / mask_bool.sum().clamp(min=1)
        if reduction == "mean":
            return nll.sum() / valid_seq.sum().clamp(min=1)
        raise ValueError(f"Unsupported reduction: {reduction!r}")

    def decode(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> list[list[int]]:
        """Run batched Viterbi decoding and return trimmed tag ID sequences."""
        batch_size, seq_len, _ = emissions.shape
        if mask is None:
            mask_bool = torch.ones((batch_size, seq_len), dtype=torch.bool, device=emissions.device)
        else:
            mask_bool = mask.bool()

        viterbi = self.start_transitions.unsqueeze(0) + emissions[:, 0]
        backpointers: list[torch.Tensor] = []

        for t in range(1, seq_len):
            scores = viterbi.unsqueeze(2) + self.transitions.unsqueeze(0)  # (B, C, C)
            best_scores, best_prev = scores.max(dim=1)  # (B, C)
            next_viterbi = best_scores + emissions[:, t]
            step_mask = mask_bool[:, t].unsqueeze(1)
            viterbi = torch.where(step_mask, next_viterbi, viterbi)
            backpointers.append(best_prev)

        viterbi = viterbi + self.end_transitions.unsqueeze(0)

        lengths = mask_bool.long().sum(dim=1).tolist()
        best_paths: list[list[int]] = []

        for b in range(batch_size):
            seq_len_b = int(lengths[b])
            if seq_len_b <= 0:
                best_paths.append([])
                continue

            best_tag = int(viterbi[b].argmax().item())
            path = [best_tag]
            for step in range(seq_len_b - 2, -1, -1):
                best_tag = int(backpointers[step][b, best_tag].item())
                path.append(best_tag)
            path.reverse()
            best_paths.append(path)

        return best_paths
