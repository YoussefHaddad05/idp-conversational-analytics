"""Small synthetic receipts for testing taggers without the WildReceipt archive."""

from __future__ import annotations

import random


def make_invoices(n: int, seed: int) -> tuple[list[list[str]], list[list[str]]]:
    """Return `n` receipts as (tokens, bio_tags) aligned with WildReceipt's 25-tag schema."""
    rng = random.Random(seed)
    items = ["Latte", "Bagel", "Salad", "Soup", "Muffin", "Juice", "Pasta", "Taco"]
    streets = ["Oak", "Pine", "Maple", "Cedar", "Elm", "Main"]
    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    token_sequences: list[list[str]] = []
    tag_sequences: list[list[str]] = []

    for _ in range(n):
        store = "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=6))
        addr_num = str(rng.randint(100, 999))
        street = rng.choice(streets)
        phone = f"({rng.randint(200, 999)}){rng.randint(100, 999)}-{rng.randint(1000, 9999)}"
        date_str = f"{rng.randint(1, 28):02d}-{rng.choice(months)}-{rng.randint(2015, 2025)}"
        time_str = f"{rng.randint(10, 22):02d}:{rng.randint(10, 59):02d}"
        item = rng.choice(items)
        price = round(rng.uniform(2.0, 25.0), 2)
        tax = round(price * 0.1, 2)
        total = round(price + tax, 2)

        # Unambiguous transition + shape structure so first-order HMMs can separate entities
        spans: list[tuple[str, list[str]]] = [
            ("STORE_NAME", [f"{store}MARKET"]),
            ("STORE_ADDR", [addr_num, street, "Ave"]),
            ("TEL", [phone]),
            ("DATE", [date_str]),
            ("TIME", [time_str]),
            ("PROD_ITEM", [f"{item}Box"]),
            ("PROD_PRICE", [f"${price:.2f}"]),
            ("O", ["Thank", "you", "TOTAL"]),
            ("TOTAL", [f"${total:.2f}"]),
        ]

        tokens: list[str] = []
        tags: list[str] = []
        for entity, words in spans:
            for w_idx, w in enumerate(words):
                tokens.append(w)
                if entity == "O":
                    tags.append("O")
                elif w_idx == 0:
                    tags.append(f"B-{entity}")
                else:
                    tags.append(f"I-{entity}")

        token_sequences.append(tokens)
        tag_sequences.append(tags)

    return token_sequences, tag_sequences
