"""Pure-PyTorch linear-chain CRF with optional IOB2 transition constraints."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn as nn


def build_iob2_constraint_masks(
    id2label: Mapping[int | str, str],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build boolean IOB2 validity masks for start tags and tag-to-tag transitions.

    Returns:
        `(allowed_start, allowed_transitions)`:
        - `allowed_start (num_tags,)`: False for `"I-*"`, True for `"O"` and `"B-*"`.
        - `allowed_transitions (num_tags, num_tags)`: False whenever `next` is `"I-X"`
          and `prev` is neither `"B-X"` nor `"I-X"`. `B-X -> B-X` remains allowed.
    """
    int_map = {int(k): str(v) for k, v in id2label.items()}
    num_tags = len(int_map)
    if set(int_map.keys()) != set(range(num_tags)):
        raise ValueError(f"id2label keys must be contiguous 0..{num_tags - 1}, got {sorted(int_map)}")

    allowed_start = torch.ones(num_tags, dtype=torch.bool)
    allowed_transitions = torch.ones((num_tags, num_tags), dtype=torch.bool)

    for tag_id, label in int_map.items():
        if label.startswith("I-"):
            allowed_start[tag_id] = False
            entity = label[2:]
            valid_prev = {f"B-{entity}", f"I-{entity}"}
            for prev_id, prev_label in int_map.items():
                if prev_label not in valid_prev:
                    allowed_transitions[prev_id, tag_id] = False

    return allowed_start, allowed_transitions


class LinearChainCRF(nn.Module):
    """Batch-first linear-chain Conditional Random Field for sequence tagging."""

    def __init__(
        self,
        num_tags: int,
        *,
        id2label: Mapping[int | str, str] | None = None,
        constraint_penalty: float = -1e4,
    ) -> None:
        super().__init__()
        if num_tags <= 0:
            raise ValueError(f"num_tags must be positive, got {num_tags}")
        self.num_tags = num_tags
        self.constraint_penalty = float(constraint_penalty)

        self.start_transitions = nn.Parameter(torch.empty(num_tags))
        self.end_transitions = nn.Parameter(torch.empty(num_tags))
        # transitions[i, j] = score of transitioning from tag i (t-1) to tag j (t)
        self.transitions = nn.Parameter(torch.empty(num_tags, num_tags))

        if id2label is not None:
            allowed_start, allowed_transitions = build_iob2_constraint_masks(id2label)
            if allowed_start.shape != (num_tags,):
                raise ValueError(
                    f"id2label length ({allowed_start.shape[0]}) != num_tags ({num_tags})"
                )
        else:
            allowed_start = torch.ones(num_tags, dtype=torch.bool)
            allowed_transitions = torch.ones((num_tags, num_tags), dtype=torch.bool)

        self.register_buffer("allowed_start", allowed_start)
        self.register_buffer("allowed_transitions", allowed_transitions)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.uniform_(self.start_transitions, -0.1, 0.1)
        nn.init.uniform_(self.end_transitions, -0.1, 0.1)
        nn.init.uniform_(self.transitions, -0.1, 0.1)

    def _effective_transitions(
        self,
        target_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return start, transition, and end tensors with IOB2 constraint masks applied."""
        eff_start = self.start_transitions.to(target_dtype).masked_fill(
            ~self.allowed_start,
            self.constraint_penalty,
        )
        eff_trans = self.transitions.to(target_dtype).masked_fill(
            ~self.allowed_transitions,
            self.constraint_penalty,
        )
        eff_end = self.end_transitions.to(target_dtype)
        return eff_start, eff_trans, eff_end

    def _compute_log_partition(
        self,
        emissions: torch.Tensor,
        mask: torch.Tensor,
        eff_start: torch.Tensor,
        eff_trans: torch.Tensor,
        eff_end: torch.Tensor,
    ) -> torch.Tensor:
        """Compute log Z(x) in log-space via the forward algorithm."""
        seq_len = emissions.shape[1]
        alpha = eff_start.unsqueeze(0) + emissions[:, 0]

        for t in range(1, seq_len):
            emit_t = emissions[:, t].unsqueeze(1)  # (B, 1, C)
            scores = alpha.unsqueeze(2) + eff_trans.unsqueeze(0) + emit_t  # (B, C, C)
            next_alpha = torch.logsumexp(scores, dim=1)  # (B, C)
            step_mask = mask[:, t].unsqueeze(1)
            alpha = torch.where(step_mask, next_alpha, alpha)

        alpha = alpha + eff_end.unsqueeze(0)
        return torch.logsumexp(alpha, dim=1)  # (B,)

    def _compute_gold_score(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor,
        eff_start: torch.Tensor,
        eff_trans: torch.Tensor,
        eff_end: torch.Tensor,
    ) -> torch.Tensor:
        """Compute unnormalized score of the gold tag sequence."""
        batch_size, seq_len = tags.shape
        batch_idx = torch.arange(batch_size, device=emissions.device)

        first_tags = tags[:, 0]
        score = eff_start[first_tags] + emissions[batch_idx, 0, first_tags]

        for t in range(1, seq_len):
            prev_tags = tags[:, t - 1]
            curr_tags = tags[:, t]
            step_score = eff_trans[prev_tags, curr_tags] + emissions[batch_idx, t, curr_tags]
            score = score + torch.where(mask[:, t], step_score, torch.zeros_like(step_score))

        lengths = mask.long().sum(dim=1)
        last_idx = (lengths - 1).clamp(min=0)
        last_tags = tags[batch_idx, last_idx]
        score = score + eff_end[last_tags]
        return score

    def neg_log_likelihood(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: torch.Tensor | None = None,
        reduction: str = "mean",
    ) -> torch.Tensor:
        """Compute negative log-likelihood loss `-log P(tags | emissions)`.

        Runs in float32 under half/bf16 AMP for numerical stability and clamps
        masked/padded tag positions (such as `-100`) to `0` before indexing.
        """
        target_dtype = (
            torch.float32 if emissions.dtype in (torch.float16, torch.bfloat16) else emissions.dtype
        )
        emissions = emissions.to(target_dtype)
        mask_bool = torch.ones_like(tags, dtype=torch.bool) if mask is None else mask.bool()

        # Clamp and mask padded tag positions before indexing transitions/emissions
        safe_tags = torch.where(mask_bool, tags.clamp(min=0, max=self.num_tags - 1), 0)
        eff_start, eff_trans, eff_end = self._effective_transitions(target_dtype)

        log_z = self._compute_log_partition(emissions, mask_bool, eff_start, eff_trans, eff_end)
        gold_score = self._compute_gold_score(
            emissions, safe_tags, mask_bool, eff_start, eff_trans, eff_end
        )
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
        target_dtype = (
            torch.float32 if emissions.dtype in (torch.float16, torch.bfloat16) else emissions.dtype
        )
        emissions = emissions.to(target_dtype)
        batch_size, seq_len, _ = emissions.shape
        if mask is None:
            mask_bool = torch.ones((batch_size, seq_len), dtype=torch.bool, device=emissions.device)
        else:
            mask_bool = mask.bool()

        eff_start, eff_trans, eff_end = self._effective_transitions(target_dtype)

        viterbi = eff_start.unsqueeze(0) + emissions[:, 0]
        backpointers: list[torch.Tensor] = []

        for t in range(1, seq_len):
            scores = viterbi.unsqueeze(2) + eff_trans.unsqueeze(0)  # (B, C, C)
            best_scores, best_prev = scores.max(dim=1)  # (B, C)
            next_viterbi = best_scores + emissions[:, t]
            step_mask = mask_bool[:, t].unsqueeze(1)
            viterbi = torch.where(step_mask, next_viterbi, viterbi)
            backpointers.append(best_prev)

        viterbi = viterbi + eff_end.unsqueeze(0)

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
