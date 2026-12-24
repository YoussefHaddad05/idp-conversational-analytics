"""Unit tests for the HMM tagger: shape buckets, Viterbi decoding, and BIO validity."""

from __future__ import annotations

import itertools
import random
from pathlib import Path

import numpy as np
import pytest

from idp_analytics.config import load_yaml
from idp_analytics.data.bio_converter import load_labels_json
from idp_analytics.models.base import count_parameters
from idp_analytics.models.hmm.features import token_shape
from idp_analytics.models.hmm.model import HMMConfig, HMMTagger
from tests.unit.synthetic_invoices import make_invoices

LABELS = load_labels_json()["labels"]
SMALL_DATA = HMMConfig(min_count=2)


@pytest.fixture(scope="module")
def fitted() -> HMMTagger:
    return HMMTagger(LABELS, SMALL_DATA).fit(*make_invoices(200, seed=1))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("token", "shape"),
    [
        ("828.69", "[NUM]"),
        ("$1,250.50", "[NUM]"),
        ("20%", "[NUM]"),
        ("$5", "[NUM]"),
        ("2", "[INT]"),
        ("90210", "[LONG_INT]"),
        ("1,234", "[LONG_INT]"),
        ("2x", "[QUANTITY]"),
        ("9:05PM", "[TIME]"),
        ("21:37:04", "[TIME]"),
        ("EUR", "[CURRENCY]"),
        ("$", "[CURRENCY]"),
        ("23-Jan-2002", "[DATE]"),
        ("2002-01-23", "[DATE]"),
        ("23/01/2002,", "[DATE]"),
        ("jason@example.com", "[EMAIL]"),
        ("www.BrooksLLC.com", "[URL]"),
        ("+(555)123-4567", "[PHONE]"),
        ("001-234-567-8901x123", "[PHONE]"),
        ("2970-559", "[MIXED_ALNUM]"),
        ("6Y1M8d-204", "[MIXED_ALNUM]"),
        ("TOTAL", "[ALL_CAPS]"),
        ("SUBTOTAL", "[ALL_CAPS]"),
        ("Trader_Joes", "[INIT_CAP]"),
        ("Richardson-Davis", "[INIT_CAP]"),
        ("#", "[PUNCT]"),
        (":", "[PUNCT]"),
        ("twen-", "[OTHER]"),
        ("فاتورة", "[OTHER]"),
    ],
)
def test_token_shape(token: str, shape: str) -> None:
    assert token_shape(token) == shape


@pytest.mark.unit
def test_viterbi_matches_brute_force() -> None:
    # Checked over a 7-label model (10 states) so that every path can be scored (10^4 = 10,000).
    labels = LABELS[:7]
    tagger = HMMTagger(labels, HMMConfig(min_count=1))
    rng = random.Random(0)
    words = ["total", "in", "words", "Acme", "12.50", "EUR"]
    docs, tags = [], []
    for _ in range(30):
        entities = [rng.randrange(4) for _ in range(4)]
        path = [
            "O" if e == 0 else labels[2 * e if i and entities[i - 1] == e else 2 * e - 1]
            for i, e in enumerate(entities)
        ]
        docs.append(rng.choices(words, k=4))
        tags.append(path)
    tagger.fit(docs, tags)

    for _ in range(5):
        obs = tagger._encode(rng.choices(words, k=4))

        def log_prob(path: tuple[int, ...], obs: list[int] = obs) -> float:
            score = tagger._log_start[path[0]] + tagger._log_emissions[path[0], obs[0]]
            for t in range(1, len(path)):
                score += tagger._log_transitions[path[t - 1], path[t]]
                score += tagger._log_emissions[path[t], obs[t]]
            return score

        n_states = len(tagger.states)
        best = max(log_prob(path) for path in itertools.product(range(n_states), repeat=4))
        assert log_prob(tuple(tagger._viterbi(obs))) == pytest.approx(best)


@pytest.mark.unit
def test_probabilities_are_normalized(fitted: HMMTagger) -> None:
    seen = fitted._emission_counts.sum(axis=1) > 0
    assert np.exp(fitted._log_start).sum() == pytest.approx(1.0)
    assert np.exp(fitted._log_transitions[seen]).sum(axis=1) == pytest.approx(1.0)
    assert np.exp(fitted._log_emissions[seen]).sum(axis=1) == pytest.approx(1.0)


@pytest.mark.unit
def test_tags_unseen_values_and_vendors(fitted: HMMTagger) -> None:
    # Dates, amounts, invoice numbers, and seller names here were never seen in training.
    tokens, tags = make_invoices(50, seed=2)
    assert fitted.predict(tokens) == tags


@pytest.mark.unit
def test_word_before_a_number_decides_its_field() -> None:
    docs = [["Tax", "1.00", "Total", "11.00"], ["Total", "9.00", "Tax", "0.80"]] * 5
    tags = [["O", "B-TAX", "O", "B-TOTAL"], ["O", "B-TOTAL", "O", "B-TAX"]] * 5
    new_docs = [["Total", "7.25"], ["Tax", "0.31"]]
    assert HMMTagger(LABELS).fit(docs, tags).predict(new_docs) == [["O", "B-TOTAL"], ["O", "B-TAX"]]

    # Without the O> states, both keywords are the same O, so both numbers get the same field.
    plain = HMMTagger(LABELS, HMMConfig(context_words=0)).fit(docs, tags).predict(new_docs)
    assert plain[0] == plain[1]


@pytest.mark.unit
def test_random_text_still_gives_valid_bio_and_no_unseen_labels(fitted: HMMTagger) -> None:
    train_labels = {tag for tags in make_invoices(200, seed=1)[1] for tag in tags}
    rng = random.Random(3)
    pool = ["TOTAL", "Date", "12.50", "zzz", "Unknown", "XYZ", "#", "01-Jan-2020", "EUR", "@"]
    for path in fitted.predict([rng.choices(pool, k=40) for _ in range(50)]):
        assert set(path) <= train_labels
        for prev, tag in zip(["O", *path], path, strict=False):
            if tag.startswith("I-"):
                assert prev[2:] == tag[2:]


@pytest.mark.unit
def test_accepts_arrays_and_edge_lengths() -> None:
    # Parquet columns come back as numpy object arrays, not lists.
    tokens, tags = make_invoices(20, seed=4)
    as_arrays = (
        [np.array(t, dtype=object) for t in tokens],
        [np.array(t, dtype=object) for t in tags],
    )
    from_arrays = HMMTagger(LABELS, SMALL_DATA).fit(*as_arrays)
    from_lists = HMMTagger(LABELS, SMALL_DATA).fit(tokens, tags)
    assert from_arrays.predict(as_arrays[0]) == from_lists.predict(tokens)
    assert from_lists.predict([[]]) == [[]]
    assert len(from_lists.predict([["TOTAL"]])[0]) == 1
    HMMTagger(LABELS).fit([["Hello"], []], [["O"], []])


@pytest.mark.unit
def test_save_load_round_trip(fitted: HMMTagger, tmp_path: Path) -> None:
    path = fitted.save(tmp_path / "hmm")
    tokens, _ = make_invoices(20, seed=5)
    for checkpoint in (path, path.parent):
        restored = HMMTagger.load(checkpoint)
        assert restored.predict(tokens) == fitted.predict(tokens)
        assert count_parameters(restored) == count_parameters(fitted) > 0


@pytest.mark.unit
@pytest.mark.parametrize(
    ("docs", "tags", "message"),
    [
        ([["a", "b"]], [["O"]], "2 tokens but 1 tags"),
        ([["a"]], [["I-TOTAL"]], "not a valid BIO"),
        ([["a", "b"]], [["O", "I-TOTAL"]], "not a valid BIO"),
        ([["a"]], [], "1 documents but 0"),
        ([[]], [[]], "without any training tokens"),
    ],
)
def test_rejects_bad_training_data(docs: list, tags: list, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        HMMTagger(LABELS).fit(docs, tags)


@pytest.mark.unit
def test_predict_before_fit_raises() -> None:
    with pytest.raises(RuntimeError, match="not fitted"):
        HMMTagger(LABELS).predict([["TOTAL"]])


@pytest.mark.unit
def test_yaml_config_matches_defaults() -> None:
    assert HMMConfig.model_validate(load_yaml("configs/models/hmm.yaml")["model"]) == HMMConfig()
