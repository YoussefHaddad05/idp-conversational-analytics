"""Batch boundary for alignment failures. Use a dedicated autocommit psycopg connection."""

import hashlib
import json
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field

from idp_analytics.storage.normalizer import NormalizedReceipt, normalize_receipt, receipt_id
from idp_analytics.storage.receipt_spans import AlignmentError


class RecurringAlignmentError(RuntimeError):
    """Stop the importer after the recurring error is durably recorded."""


def token_digest(tokens: Sequence[str]) -> str:
    return hashlib.sha256(json.dumps(list(tokens), ensure_ascii=False).encode()).hexdigest()


class CorrectionEvidence(BaseModel):
    kind: Literal["retag", "manual"]
    reference: str = Field(min_length=1)  # fresh tagging job ID or manual review record
    token_digest: str  # captured by the tagging/review step


def normalize_for_batch(
    connection,
    batch_id: str,
    sample_id: str,
    tokens: Sequence[str],
    bio_tags: Sequence[str],
    *,
    evidence: CorrectionEvidence | None = None,
    **kwargs,
) -> NormalizedReceipt | None:
    """Skip first failures. An unresolved retry in a subsequent batch stops that batch."""
    if not connection.autocommit or not batch_id.strip():
        raise ValueError("Use a dedicated autocommit log connection and a nonempty batch_id")
    key = receipt_id(sample_id)
    digest = token_digest(tokens)
    result = None
    stop = False
    with connection.transaction():
        connection.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (key,))
        prev = connection.execute(
            "SELECT status, batch_id, token_digest FROM receipt_ingestion_log "
            "WHERE doc_id = %s ORDER BY event_id DESC LIMIT 1",
            (key,),
        ).fetchone()
        pending = prev and prev[0] == "PENDING_FIX"
        try:
            if pending and (
                not evidence
                or not evidence.reference.strip()
                or evidence.token_digest != digest
                or (evidence.kind == "retag" and digest != prev[2])
            ):
                raise AlignmentError(f"{sample_id}: missing or mismatched correction evidence")
            result = normalize_receipt(sample_id, tokens, bio_tags, **kwargs)
        except AlignmentError as exc:
            status, detail = "PENDING_FIX", str(exc)
            stop = bool(pending and batch_id != prev[1])
        else:
            if not pending:
                return result
            status, detail = "RESOLVED", evidence.model_dump_json()
        connection.execute(
            "INSERT INTO receipt_ingestion_log "
            "(doc_id, sample_id, batch_id, token_digest, status, detail) VALUES (%s,%s,%s,%s,%s,%s)",
            (
                key,
                sample_id,
                batch_id,
                prev[2] if pending and not result else digest,
                status,
                detail,
            ),
        )
    if stop:
        raise RecurringAlignmentError(detail)
    return result
