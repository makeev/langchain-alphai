"""LangChain standard unit-test suites (langchain-tests)."""

from __future__ import annotations

from typing import Any

from langchain_tests.unit_tests import ToolsUnitTests

from langchain_alphai import (
    AlphaAIInsiderNews,
    AlphaAIInsiderSummary,
    AlphaAINewsSearch,
    AlphaAITickerSentiment,
)


class TestAlphaAINewsSearchUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[AlphaAINewsSearch]:
        return AlphaAINewsSearch

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "test"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"symbol": "NVDA", "min_relevance": 7}


class TestAlphaAIInsiderNewsUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[AlphaAIInsiderNews]:
        return AlphaAIInsiderNews

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "test"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"symbol": "NVDA"}


class TestAlphaAITickerSentimentUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[AlphaAITickerSentiment]:
        return AlphaAITickerSentiment

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "test"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"ticker": "NVDA"}


class TestAlphaAIInsiderSummaryUnit(ToolsUnitTests):
    @property
    def tool_constructor(self) -> type[AlphaAIInsiderSummary]:
        return AlphaAIInsiderSummary

    @property
    def tool_constructor_params(self) -> dict[str, Any]:
        return {"api_key": "test"}

    @property
    def tool_invoke_params_example(self) -> dict[str, Any]:
        return {"ticker": "NVDA"}
