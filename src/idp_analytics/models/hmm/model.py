"""Supervised first-order Hidden Markov Model tagger with Viterbi decoding.

Hidden states are the frozen BIO labels and observations are word tokens. All three
distributions (start, transition, emission) are relative frequencies counted on the training
split with Lidstone smoothing, so fitting is a single pass with no gradient steps.

Three structural rules are built in:
- The plain ``O`` label forgets which word it was, so the model could not tell the number after
  "Total" from the number after "Tax". The ``O`` words just before a field therefore get a state
  of their own, such as ``O>TOTAL``. They are turned back into ``O`` in the predictions.
- Transitions that break BIO (such as ``O -> I-TOTAL``) have zero probability, so every
  predicted sequence is valid strict BIO.
- Labels that never occur in training are never predicted. Smoothing alone would give them a
  flat emission distribution that attracts rare words.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from idp_analytics.config import resolve_path
from idp_analytics.models.base import BaseSequenceTagger
from idp_analytics.models.hmm.features import SHAPES, VALUE_SHAPES, token_shape

MODEL_FILENAME = "hmm.json"
CONTEXT_PREFIX = "O>"


class HMMConfig(BaseModel):
    """Typed representation of the `model` section of configs/models/hmm.yaml."""

    model_config = ConfigDict(extra="forbid")

    min_count: int = Field(default=2, ge=1)
    lowercase: bool = True
    context_words: int = Field(default=3, ge=0)
    transition_alpha: float = Field(default=1.0, gt=0)
    emission_alpha: float = Field(default=0.01, gt=0)


def _smoothed_log_probs(counts: np.ndarray, alpha: float, allowed: np.ndarray) -> np.ndarray:
    """Lidstone-smooth each row over its allowed entries. Everything else becomes -inf."""
    smoothed = np.where(allowed, counts + alpha, 0.0)
    totals = smoothed.sum(axis=-1, keepdims=True)
    probs = np.divide(smoothed, totals, out=np.zeros_like(smoothed), where=totals > 0)
    with np.errstate(divide="ignore"):
        return np.log(probs)


class HMMTagger(BaseSequenceTagger):
    """Word-level BIO tagger implementing the shared `BaseSequenceTagger` interface."""

    MODEL_NAME = "hmm"

    def __init__(self, labels: Sequence[str], config: HMMConfig | None = None) -> None:
        self.labels = list(labels)
        self.config = config or HMMConfig()
        fields = [label[2:] for label in self.labels if label.startswith("B-")]
        context = [CONTEXT_PREFIX + field for field in fields] if self.config.context_words else []
        self.states = [*self.labels, *context]
        self._state2id = {state: idx for idx, state in enumerate(self.states)}
        self._valid_start, self._valid_transitions = self._bio_masks()
        self._vocab: dict[str, int] | None = None

    def fit(
        self,
        tokens_list: Iterable[Sequence[str]],
        tags_list: Iterable[Sequence[str]],
    ) -> HMMTagger:
        """Estimate all probabilities from training documents and their BIO tags."""
        documents = [[str(tok) for tok in tokens] for tokens in tokens_list]
        paths = [[self._state2id[str(tag)] for tag in tags] for tags in tags_list]
        self._check_training_data(documents, paths)
        paths = [self._add_context(path) for path in paths]

        word_counts = Counter(
            self._word(tok)
            for tokens in documents
            for tok in tokens
            if token_shape(tok) not in VALUE_SHAPES
        )
        words = sorted(w for w, count in word_counts.items() if count >= self.config.min_count)
        self._vocab = {symbol: idx for idx, symbol in enumerate([*SHAPES, *words])}

        n_states = len(self.states)
        self._start_counts = np.zeros(n_states, dtype=np.int64)
        self._transition_counts = np.zeros((n_states, n_states), dtype=np.int64)
        self._emission_counts = np.zeros((n_states, len(self._vocab)), dtype=np.int64)
        for tokens, path in zip(documents, paths, strict=True):
            if not tokens:
                continue
            self._start_counts[path[0]] += 1
            np.add.at(self._transition_counts, (path[:-1], path[1:]), 1)
            np.add.at(self._emission_counts, (path, self._encode(tokens)), 1)

        self._estimate()
        return self

    def predict(self, tokens_list: Iterable[Sequence[str]], **_: Any) -> list[list[str]]:
        """Return the most probable BIO tag sequence for each document."""
        self._require_fitted()
        n_labels = len(self.labels)
        return [
            [
                self.labels[state] if state < n_labels else "O"
                for state in self._viterbi(self._encode(tokens))
            ]
            for tokens in tokens_list
        ]

    def save(self, output_dir: str | Path) -> Path:
        """Write the config, vocabulary, and raw counts to `<output_dir>/hmm.json`."""
        self._require_fitted()
        path = resolve_path(output_dir) / MODEL_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {
            "config": self.config.model_dump(),
            "labels": self.labels,
            "vocab": list(self._vocab),
            "start_counts": self._start_counts.tolist(),
            "transition_counts": self._transition_counts.tolist(),
            "emission_counts": self._emission_counts.tolist(),
        }
        with path.open("w", encoding="utf-8") as fh:
            json.dump(state, fh, ensure_ascii=False)
        return path

    @classmethod
    def load(cls, checkpoint_path: str | Path, **_: Any) -> HMMTagger:
        """Rebuild a fitted tagger from `hmm.json` or from the directory that holds it."""
        path = resolve_path(checkpoint_path)
        if path.is_dir():
            path = path / MODEL_FILENAME
        with path.open("r", encoding="utf-8") as fh:
            state = json.load(fh)
        tagger = cls(state["labels"], HMMConfig.model_validate(state["config"]))
        tagger._vocab = {symbol: idx for idx, symbol in enumerate(state["vocab"])}
        tagger._start_counts = np.array(state["start_counts"], dtype=np.int64)
        tagger._transition_counts = np.array(state["transition_counts"], dtype=np.int64)
        tagger._emission_counts = np.array(state["emission_counts"], dtype=np.int64)
        tagger._estimate()
        return tagger

    @property
    def param_count(self) -> int:
        """Number of non-zero start, transition, and emission probabilities."""
        self._require_fitted()
        tables = (self._log_start, self._log_transitions, self._log_emissions)
        return int(sum(np.isfinite(table).sum() for table in tables))

    def _bio_masks(self) -> tuple[np.ndarray, np.ndarray]:
        """Boolean masks of the states that may start a document and may follow each other."""
        valid_start = np.array([not state.startswith("I-") for state in self.states])
        valid_transitions = np.tile(valid_start, (len(self.states), 1))
        for nxt, state in enumerate(self.states):
            if state.startswith("I-"):
                entity = state[2:]
                for prev, prev_state in enumerate(self.states):
                    valid_transitions[prev, nxt] = prev_state in (f"B-{entity}", f"I-{entity}")
        return valid_start, valid_transitions

    def _add_context(self, path: list[int]) -> list[int]:
        """Move up to `context_words` O words before each field into that field's O> state."""
        with_context = list(path)
        for start, state in enumerate(path):
            if not self.states[state].startswith("B-"):
                continue
            field = self.states[state][2:]
            for idx in range(start - 1, max(start - 1 - self.config.context_words, -1), -1):
                if self.states[path[idx]] != "O":
                    break
                with_context[idx] = self._state2id[CONTEXT_PREFIX + field]
        return with_context

    def _check_training_data(self, documents: list[list[str]], paths: list[list[int]]) -> None:
        if len(documents) != len(paths):
            raise ValueError(f"{len(documents)} documents but {len(paths)} tag sequences.")
        if not any(documents):
            raise ValueError("Cannot fit an HMM without any training tokens.")
        for idx, (tokens, path) in enumerate(zip(documents, paths, strict=True)):
            if len(tokens) != len(path):
                raise ValueError(f"Document {idx}: {len(tokens)} tokens but {len(path)} tags.")
            if path and not (
                self._valid_start[path[0]] and self._valid_transitions[path[:-1], path[1:]].all()
            ):
                raise ValueError(f"Document {idx}: tags are not a valid BIO sequence.")

    def _word(self, token: str) -> str:
        return token.lower() if self.config.lowercase else token

    def _encode(self, tokens: Sequence[str]) -> list[int]:
        """Map tokens to vocabulary ids, using the shape bucket for values and unknown words."""
        ids = []
        for token in map(str, tokens):
            shape = token_shape(token)
            symbol = shape if shape in VALUE_SHAPES else self._word(token)
            ids.append(self._vocab.get(symbol, self._vocab[shape]))
        return ids

    def _estimate(self) -> None:
        """Turn raw counts into smoothed log-probabilities."""
        cfg = self.config
        seen = self._emission_counts.sum(axis=1) > 0
        self._log_start = _smoothed_log_probs(
            self._start_counts, cfg.transition_alpha, self._valid_start & seen
        )
        self._log_transitions = _smoothed_log_probs(
            self._transition_counts, cfg.transition_alpha, self._valid_transitions & seen
        )
        self._log_emissions = _smoothed_log_probs(
            self._emission_counts, cfg.emission_alpha, seen[:, None]
        )

    def _viterbi(self, observations: list[int]) -> list[int]:
        """Find the highest-probability state path in log space."""
        if not observations:
            return []
        n_steps, n_states = len(observations), len(self.states)
        emissions = self._log_emissions[:, observations]
        back = np.zeros((n_steps, n_states), dtype=np.int64)
        score = self._log_start + emissions[:, 0]
        for t in range(1, n_steps):
            candidates = score[:, None] + self._log_transitions
            back[t] = candidates.argmax(axis=0)
            score = candidates.max(axis=0) + emissions[:, t]

        path = [int(score.argmax())]
        for t in range(n_steps - 1, 0, -1):
            path.append(int(back[t, path[-1]]))
        return path[::-1]

    def _require_fitted(self) -> None:
        if self._vocab is None:
            raise RuntimeError("HMMTagger is not fitted. Call fit() or load() first.")
