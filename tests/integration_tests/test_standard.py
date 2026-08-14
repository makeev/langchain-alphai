"""LangChain standard integration suites — live API calls, need ALPHAI_API_KEY.

Run explicitly: ``pytest tests/integration_tests``.
"""

from __future__ import annotations

import os
from typing import Any

import pytest
from langchain_tests.integration_tests import (
    RetrieversIntegrationTests,
    ToolsIntegrationTests,
)

from langchain_alphai import (
    AlphaAIInsiderNews,
    AlphaAIInsiderSummary,
    AlphaAINewsRetriever,
    AlphaAINewsSearch,
    AlphaAITickerSentiment,
)

pytestmark = pytest.mark.skipif(
    not os.environ.get("ALPHAI_API_KEY"),
    reason="live integration tests need ALPHAI_API_KEY",
)


class TestAlphaAINewsSearchIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[AlphaAINewsSearch]:
        return AlphaAINewsSearch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"symbol": "NVDA", "min_relevance": 5, "max_results": 3}


class TestAlphaAIInsiderNewsIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[AlphaAIInsiderNews]:
        return AlphaAIInsiderNews

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"max_results": 3}


class TestAlphaAITickerSentimentIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[AlphaAITickerSentiment]:
        return AlphaAITickerSentiment

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"ticker": "NVDA"}


class TestAlphaAIInsiderSummaryIntegration(ToolsIntegrationTests):
    @property
    def tool_constructor(self) -> type[AlphaAIInsiderSummary]:
        return AlphaAIInsiderSummary

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"ticker": "NVDA"}


class TestAlphaAINewsRetrieverIntegration(RetrieversIntegrationTests):
    @property
    def retriever_constructor(self) -> type[AlphaAINewsRetriever]:
        return AlphaAINewsRetriever

    @property
    def retriever_constructor_params(self) -> dict[str, Any]:
        return {"k": 3}

    @property
    def retriever_query_example(self) -> str:
        return "NVDA"
