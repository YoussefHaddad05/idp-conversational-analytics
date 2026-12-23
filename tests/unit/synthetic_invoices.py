"""Small made-up invoices for testing the taggers without the FATURA2 download."""

from __future__ import annotations

import random

from idp_analytics.config import load_dataset_config
from idp_analytics.data.bio_converter import convert_tags_to_bio

_FIRST = ["Alice", "Brandi", "Jason", "Michael", "Nadia", "Omar", "Priya", "Tomas"]
_LAST = ["Greene", "Hassan", "Lopez", "Roberts", "Sosa", "Sparks", "Weber", "Young"]
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def make_invoices(n: int, seed: int) -> tuple[list[list[str]], list[list[str]]]:
    """Return `n` invoices as (tokens, bio_tags), tagged by the project's own BIO converter."""
    rng = random.Random(seed)
    tag_to_entity = load_dataset_config().preprocessing.raw_tag_to_entity
    entity_to_tag = {entity: tag for tag, entity in tag_to_entity.items()}

    def date() -> str:
        return f"{rng.randint(1, 28):02d}-{rng.choice(_MONTHS)}-{rng.randint(1990, 2025)}"

    token_sequences, tag_sequences = [], []
    for _ in range(n):
        surname = "".join(rng.choices("abcdefghijklmnopqrstuvwxyz", k=7)).capitalize()
        fields = [
            ("SELLER_NAME", f"{surname} {rng.choice(['LLC', 'PLC', 'Inc'])}"),
            ("INVOICE_NUMBER", f"Invoice number {rng.randint(1000, 9999)}-{rng.randint(100, 999)}"),
            ("INVOICE_DATE", f"Invoice Date {date()}"),
            ("DUE_DATE", f"Due Date {date()}"),
            ("BUYER", f"Buyer {rng.choice(_FIRST)} {rng.choice(_LAST)}"),
            ("O", "Terms and Conditions will be charged if payment is late"),
            ("TOTAL", f"TOTAL {rng.uniform(5, 999):.2f} {rng.choice(['EUR', 'USD'])}"),
        ]
        tokens = [word for _, text in fields for word in text.split()]
        raw_tags = [entity_to_tag[entity] for entity, text in fields for _ in text.split()]
        token_sequences.append(tokens)
        tag_sequences.append(convert_tags_to_bio(raw_tags, tag_to_entity))
    return token_sequences, tag_sequences
