"""Conversational analytics retrieval, LLM client, Text-to-SQL, and charts."""

from idp_analytics.analytics.charts import build_chart_spec
from idp_analytics.analytics.llm_client import (
    BaseLLMClient,
    FallbackLLMClient,
    GeminiLLMClient,
    LLMClient,
    LLMResponseFormatError,
    MissingAPIKeyError,
    MockLLMClient,
    OpenAICompatibleLLMClient,
    StaticLLMClient,
    create_llm_client,
    is_missing_api_key,
    strip_markdown_fences,
)
from idp_analytics.analytics.pipeline import ConversationalAnalyticsPipeline
from idp_analytics.analytics.rag import (
    RAGResult,
    RAGRetriever,
    build_citations,
    format_rag_context,
)
from idp_analytics.analytics.router import QueryRouter
from idp_analytics.analytics.summarizer import ResponseSummarizer
from idp_analytics.analytics.text_to_sql import (
    ALLOWED_ANALYTICS_TABLES,
    SQLQueryResult,
    SQLValidationError,
    TextToSQLEngine,
    get_analytics_schema_prompt,
    validate_sql,
)

__all__ = [
    "ALLOWED_ANALYTICS_TABLES",
    "BaseLLMClient",
    "ConversationalAnalyticsPipeline",
    "FallbackLLMClient",
    "GeminiLLMClient",
    "LLMClient",
    "LLMResponseFormatError",
    "MissingAPIKeyError",
    "MockLLMClient",
    "OpenAICompatibleLLMClient",
    "QueryRouter",
    "RAGResult",
    "RAGRetriever",
    "ResponseSummarizer",
    "SQLQueryResult",
    "SQLValidationError",
    "StaticLLMClient",
    "TextToSQLEngine",
    "build_chart_spec",
    "build_citations",
    "create_llm_client",
    "format_rag_context",
    "get_analytics_schema_prompt",
    "is_missing_api_key",
    "strip_markdown_fences",
    "validate_sql",
]
