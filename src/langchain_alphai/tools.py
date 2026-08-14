"""LangChain tools over the AlphaAI financial-news API.

All tools authenticate with an AlphaAI API key (free tier available, no card)
— see https://alphai.io/developers. The key is read from the
``ALPHAI_API_KEY`` environment variable unless passed explicitly.
"""

from __future__ import annotations

from typing import Any

from alphai import AsyncClient, Client
from langchain_core.callbacks import (
    AsyncCallbackManagerForToolRun,
    CallbackManagerForToolRun,
)
from langchain_core.tools import BaseTool
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, Field, PrivateAttr, SecretStr

from langchain_alphai._mapping import article_to_dict, model_to_plain_dict

DEFAULT_MAX_RESULTS = 10

CATEGORIES = (
    "earnings, mergers_acquisitions, regulation, macro_economy, sector_analysis, "
    "market_movers, technology, commodities, crypto, ipo, geopolitics, insider, "
    "corporate_actions, other"
)

_SYMBOL_DESCRIPTION = (
    "Ticker to filter by, e.g. 'NVDA'. Crypto uses '<SYM>-USD' ('BTC-USD'); "
    "foreign listings use the Yahoo suffix ('VOD.L')."
)


class _AlphaAIBaseTool(BaseTool):
    """Shared AlphaAI client plumbing; not a tool itself."""

    api_key: SecretStr = Field(
        default_factory=secret_from_env("ALPHAI_API_KEY", default=""),
        description="AlphaAI API key; defaults to the ALPHAI_API_KEY env var.",
    )
    _client: Client | None = PrivateAttr(default=None)

    def _sync_client(self) -> Client:
        if self._client is None:
            self._client = Client(api_key=self.api_key.get_secret_value() or None)
        return self._client

    def _async_client(self) -> AsyncClient:
        # A fresh client per call: AsyncClient binds to the running event loop,
        # so caching one across calls (and loops) is unsafe.
        return AsyncClient(api_key=self.api_key.get_secret_value() or None)


class AlphaAINewsSearchInput(BaseModel):
    """Input for AlphaAINewsSearch."""

    symbol: str | None = Field(default=None, description=_SYMBOL_DESCRIPTION)
    category: str | None = Field(
        default=None, description=f"Category filter. One of: {CATEGORIES}."
    )
    min_relevance: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description=(
            "Only articles at or above this 1-10 market-relevance floor; "
            "7 and up keeps only high-signal news."
        ),
    )
    max_results: int | None = Field(
        default=None, ge=1, le=50, description="Maximum number of articles to return."
    )


class AlphaAINewsSearch(_AlphaAIBaseTool):
    """Tool that fetches AI-scored financial news from AlphaAI.

    Every article carries tickers, a category, and a 1-10 relevance score;
    results come newest first. Filters set on the instance are defaults and
    can be overridden per call.

    ```python
    from langchain_alphai import AlphaAINewsSearch

    tool = AlphaAINewsSearch(min_relevance=7)
    tool.invoke({"symbol": "NVDA"})
    ```
    """

    name: str = "alphai_news_search"
    description: str = (
        "Fetch recent financial news from AlphaAI's AI-scored feed, newest first. "
        "Every article is tagged with tickers, a category, and a 1-10 market-relevance "
        "score. Filter by ticker symbol, category, and a minimum relevance floor. "
        "Use it for questions about recent news on a stock, a sector, or the market."
    )
    args_schema: type[BaseModel] = AlphaAINewsSearchInput

    symbol: str | None = None
    """Default ticker filter, e.g. ``"NVDA"``."""
    category: str | None = None
    """Default category filter, e.g. ``"earnings"``."""
    min_relevance: int | None = None
    """Default 1-10 relevance floor."""
    collapse_stories: bool = False
    """Collapse same-story coverage into one item."""
    max_results: int = DEFAULT_MAX_RESULTS
    """Default maximum number of articles."""
    include_analysis: bool = False
    """Include per-ticker AI impact analysis (sentiment + summary) in results."""

    def _run(
        self,
        symbol: str | None = None,
        category: str | None = None,
        min_relevance: int | None = None,
        max_results: int | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        articles = self._sync_client().news.iter(
            symbol=symbol if symbol is not None else self.symbol,
            category=category if category is not None else self.category,
            min_relevance=min_relevance if min_relevance is not None else self.min_relevance,
            collapse_stories=self.collapse_stories,
            max_items=max_results if max_results is not None else self.max_results,
        )
        return {
            "results": [
                article_to_dict(article, include_analysis=self.include_analysis)
                for article in articles
            ]
        }

    async def _arun(
        self,
        symbol: str | None = None,
        category: str | None = None,
        min_relevance: int | None = None,
        max_results: int | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        async with self._async_client() as client:
            results = [
                article_to_dict(article, include_analysis=self.include_analysis)
                async for article in client.news.iter(
                    symbol=symbol if symbol is not None else self.symbol,
                    category=category if category is not None else self.category,
                    min_relevance=(
                        min_relevance if min_relevance is not None else self.min_relevance
                    ),
                    collapse_stories=self.collapse_stories,
                    max_items=max_results if max_results is not None else self.max_results,
                )
            ]
        return {"results": results}


class AlphaAIInsiderNewsInput(BaseModel):
    """Input for AlphaAIInsiderNews."""

    symbol: str | None = Field(
        default=None,
        description="Ticker to filter by, e.g. 'NVDA'; share-class siblings are included.",
    )
    min_relevance: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description=(
            "1-10 floor. On this feed the score is deterministic from the event's "
            "dollar value, so a higher floor means larger trades only."
        ),
    )
    max_results: int | None = Field(
        default=None, ge=1, le=50, description="Maximum number of events to return."
    )


class AlphaAIInsiderNews(_AlphaAIBaseTool):
    """Tool that fetches SEC Form 4 insider-trading events from AlphaAI.

    Every result is one insider event (a filing's grouped buy/sell
    transactions) with a structured ``insider`` block: side, shares, average
    price, total value, who traded, and whether it was a pre-planned 10b5-1
    sale.

    ```python
    from langchain_alphai import AlphaAIInsiderNews

    tool = AlphaAIInsiderNews()
    tool.invoke({"symbol": "NVDA", "min_relevance": 7})
    ```
    """

    name: str = "alphai_insider_news"
    description: str = (
        "Fetch recent SEC Form 4 insider-trading events, newest first. Each result "
        "names the insider and their role, the side (buy/sell), shares, average "
        "price, total dollar value, and whether the sale was pre-planned (10b5-1). "
        "Use it for questions about what executives and directors are buying or "
        "selling. min_relevance works as an only-large-trades dial."
    )
    args_schema: type[BaseModel] = AlphaAIInsiderNewsInput

    symbol: str | None = None
    """Default ticker filter."""
    min_relevance: int | None = None
    """Default 1-10 floor (higher = larger trades only)."""
    max_results: int = DEFAULT_MAX_RESULTS
    """Default maximum number of events."""

    def _run(
        self,
        symbol: str | None = None,
        min_relevance: int | None = None,
        max_results: int | None = None,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        articles = self._sync_client().news.insider_iter(
            symbol=symbol if symbol is not None else self.symbol,
            min_relevance=min_relevance if min_relevance is not None else self.min_relevance,
            max_items=max_results if max_results is not None else self.max_results,
        )
        return {"results": [article_to_dict(article) for article in articles]}

    async def _arun(
        self,
        symbol: str | None = None,
        min_relevance: int | None = None,
        max_results: int | None = None,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        async with self._async_client() as client:
            results = [
                article_to_dict(article)
                async for article in client.news.insider_iter(
                    symbol=symbol if symbol is not None else self.symbol,
                    min_relevance=(
                        min_relevance if min_relevance is not None else self.min_relevance
                    ),
                    max_items=max_results if max_results is not None else self.max_results,
                )
            ]
        return {"results": results}


class AlphaAITickerInput(BaseModel):
    """Input for the per-ticker rollup tools."""

    ticker: str = Field(description="Ticker symbol, e.g. 'NVDA'.")


class AlphaAITickerSentiment(_AlphaAIBaseTool):
    """Tool that returns a 7-day AI news-sentiment rollup for one ticker.

    ```python
    from langchain_alphai import AlphaAITickerSentiment

    AlphaAITickerSentiment().invoke({"ticker": "NVDA"})
    ```
    """

    name: str = "alphai_ticker_sentiment"
    description: str = (
        "Get a 7-day rollup of AI-assessed news sentiment for one stock: how many "
        "covered articles were bullish, neutral, or bearish, with a per-day "
        "breakdown. Use it to gauge how press coverage leans on a ticker right now."
    )
    args_schema: type[BaseModel] = AlphaAITickerInput

    def _run(
        self,
        ticker: str,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        return model_to_plain_dict(self._sync_client().symbols.sentiment_summary(ticker))

    async def _arun(
        self,
        ticker: str,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        async with self._async_client() as client:
            return model_to_plain_dict(await client.symbols.sentiment_summary(ticker))


class AlphaAIInsiderSummary(_AlphaAIBaseTool):
    """Tool that returns a 30-day SEC Form 4 insider-activity rollup for one ticker.

    ```python
    from langchain_alphai import AlphaAIInsiderSummary

    AlphaAIInsiderSummary().invoke({"ticker": "NVDA"})
    ```
    """

    name: str = "alphai_insider_summary"
    description: str = (
        "Get a 30-day rollup of SEC Form 4 insider activity for one stock: buy and "
        "sell counts, total dollar values per side, and the most active insiders. "
        "Use it to answer whether insiders are net buying or selling a ticker."
    )
    args_schema: type[BaseModel] = AlphaAITickerInput

    def _run(
        self,
        ticker: str,
        run_manager: CallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        return model_to_plain_dict(self._sync_client().symbols.insider_summary(ticker))

    async def _arun(
        self,
        ticker: str,
        run_manager: AsyncCallbackManagerForToolRun | None = None,
    ) -> dict[str, Any]:
        async with self._async_client() as client:
            return model_to_plain_dict(await client.symbols.insider_summary(ticker))
