"""Deterministic ChartSpec builder validated against actual SQL query columns."""

from __future__ import annotations

import math
import re
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from idp_analytics.analytics.text_to_sql import SQLQueryResult
from idp_analytics.schemas import ChartSpec

_PIE_HINT_RE = re.compile(
    r"\b(share|breakdown|proportion|percentage|percent|split|ratio|distribution)\b",
    re.I,
)
_TEMPORAL_NAME_RE = re.compile(
    r"^(?:[a-z0-9]+_)*?(?:date|month|year|week|day|quarter|period|timestamp|created_at|time_bucket)"
    r"(?:_(?:start|end|bucket|at))?$",
    re.I,
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}(?:-\d{2})?(?:[T\s].*)?$")
_ID_COLUMNS = frozenset(
    {"doc_id", "item_id", "session_id", "message_id", "sample_id", "event_id", "id"}
)


def _is_numeric_value(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, int):
        return True
    if isinstance(val, float):
        return math.isfinite(val)
    if isinstance(val, Decimal):
        return val.is_finite()
    return False


def _is_temporal_column(col: str, values: list[Any]) -> bool:
    if _TEMPORAL_NAME_RE.search(col):
        return True
    non_null = [v for v in values if v is not None]
    if not non_null:
        return False
    return all(
        isinstance(v, (date, datetime))
        or (isinstance(v, str) and bool(_ISO_DATE_RE.match(v.strip())))
        for v in non_null[:10]
    )


def _is_numeric_column(col: str, values: list[Any]) -> bool:
    if col.lower() in _ID_COLUMNS:
        return False
    non_null = [v for v in values if v is not None]
    return bool(non_null) and all(_is_numeric_value(v) for v in non_null)


def _make_title(question: str, x_col: str | None, y_cols: list[str]) -> str:
    cleaned = question.strip()
    if cleaned:
        return cleaned[:200]
    if x_col and y_cols:
        return f"{', '.join(y_cols)} by {x_col}"[:200]
    if y_cols:
        return f"Summary: {', '.join(y_cols)}"[:200]
    return "Query Results"


def _normalize_chart_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Coerce finite Decimal values to float so ChartSpec JSON always keeps numbers numeric."""
    return [
        {
            key: (float(val) if isinstance(val, Decimal) and val.is_finite() else val)
            for key, val in row.items()
        }
        for row in rows
    ]


def build_chart_spec(
    question: str,
    result: SQLQueryResult,
    *,
    preferred_type: str | None = None,
) -> ChartSpec | None:
    """Infer and validate a deterministic `ChartSpec` from `SQLQueryResult`."""
    if result.error or not result.rows or not result.columns:
        return None

    # Do not force a chart on single-cell scalar KPI results
    if len(result.rows) == 1 and len(result.columns) == 1:
        return None

    normalized_rows = _normalize_chart_rows(result.rows)
    columns = list(result.columns)
    col_values = {col: [row.get(col) for row in normalized_rows] for col in columns}

    time_cols: list[str] = []
    num_cols: list[str] = []
    cat_cols: list[str] = []

    for col in columns:
        if col.lower() in _ID_COLUMNS:
            continue
        vals = col_values[col]
        if all(v is None for v in vals):
            continue
        if _is_temporal_column(col, vals):
            time_cols.append(col)
        elif _is_numeric_column(col, vals):
            num_cols.append(col)
        else:
            cat_cols.append(col)

    if not time_cols and not num_cols and not cat_cols:
        return None

    title = _make_title(question, None, num_cols)

    # Single-row multi-column aggregates -> tabular KPI/table view
    if len(normalized_rows) == 1:
        return ChartSpec(
            chart_type="table",
            title=title,
            x_column=None,
            y_columns=num_cols[:4],
            aggregation_note="Single-row summary table",
            data=normalized_rows,
        )

    if preferred_type == "table":
        return ChartSpec(
            chart_type="table",
            title=title,
            x_column=None,
            y_columns=num_cols[:4],
            aggregation_note="Tabular view",
            data=normalized_rows,
        )

    use_temporal = False
    if time_cols and num_cols:
        time_nulls = sum(v is None for v in col_values[time_cols[0]])
        has_cleaner_cat = any(
            sum(v is None for v in col_values[c]) < time_nulls for c in cat_cols
        )
        use_temporal = time_nulls == 0 or not has_cleaner_cat

    if use_temporal:
        x_col = time_cols[0]
        y_cols = num_cols[:4]
        chart_type = preferred_type if preferred_type in {"line", "area", "bar"} else "line"
        return ChartSpec(
            chart_type=chart_type,
            title=_make_title(question, x_col, y_cols),
            x_column=x_col,
            y_columns=y_cols,
            aggregation_note=f"Time series plotted along {x_col}",
            data=normalized_rows,
        )

    if cat_cols and num_cols:
        x_col = cat_cols[0]
        primary_y = num_cols[0]
        non_negative = all(
            (row.get(primary_y) or 0) >= 0 for row in normalized_rows if row.get(primary_y) is not None
        )
        wants_pie = preferred_type == "pie" or (
            preferred_type is None
            and len(normalized_rows) <= 8
            and non_negative
            and bool(_PIE_HINT_RE.search(question))
        )
        if wants_pie and non_negative:
            return ChartSpec(
                chart_type="pie",
                title=_make_title(question, x_col, [primary_y]),
                x_column=x_col,
                y_columns=[primary_y],
                aggregation_note=f"Share breakdown of {primary_y} across {x_col}",
                data=normalized_rows,
            )

        y_cols = num_cols[:4]
        chart_type = preferred_type if preferred_type in {"bar", "line"} else "bar"
        return ChartSpec(
            chart_type=chart_type,
            title=_make_title(question, x_col, y_cols),
            x_column=x_col,
            y_columns=y_cols,
            aggregation_note=f"Grouped comparison by {x_col}",
            data=normalized_rows,
        )

    if len(num_cols) >= 2 and not cat_cols:
        x_col = num_cols[0]
        y_col = num_cols[1]
        chart_type = preferred_type if preferred_type in {"scatter", "bar"} else "scatter"
        return ChartSpec(
            chart_type=chart_type,
            title=_make_title(question, x_col, [y_col]),
            x_column=x_col,
            y_columns=[y_col],
            aggregation_note=f"Numeric correlation ({y_col} vs {x_col})",
            data=normalized_rows,
        )

    return ChartSpec(
        chart_type="table",
        title=title,
        x_column=None,
        y_columns=num_cols[:4],
        aggregation_note="Detail table (no numeric chart axis)",
        data=normalized_rows,
    )
