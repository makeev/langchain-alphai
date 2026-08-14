"""LangChain retriever over the AlphaAI financial-news feed."""

from __future__ import annotations

from alphai import AsyncClient, Client
from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.utils import secret_from_env
from pydantic import Field, PrivateAttr, SecretStr

from langchain_alphai._mapping import article_to_document
from langchain_alphai.tools import DEFAULT_MAX_RESULTS


class AlphaAINewsRetriever(BaseRetriever):
    """Retrieves AI-scored financial news for a ticker as Documents.

    The query is a ticker symbol (``"NVDA"``; crypto ``"BTC-USD"``, foreign
    listings the Yahoo suffix ``"VOD.L"``) — an empty query returns the
    market-wide feed. Each Document's ``page_content`` is the article title
    plus summary; ``metadata`` carries the enrichment (tickers, category,
    1-10 ``relevance_score``, source, url, publish time).

    Requires an AlphaAI API key (free tier available, no card) — see
    https://alphai.io/developers. The key is read from the ``ALPHAI_API_KEY``
    environment variable by default.

    ```python
    from langchain_alphai import AlphaAINewsRetriever

    retriever = AlphaAINewsRetriever(min_relevance=7, k=5)
    docs = retriever.invoke("NVDA")
    ```
    """

    api_key: SecretStr = Field(
        default_factory=secret_from_env("ALPHAI_API_KEY", default=""),
        description="AlphaAI API key; defaults to the ALPHAI_API_KEY env var.",
    )
    k: int = DEFAULT_MAX_RESULTS
    """Number of Documents to return."""
    category: str | None = None
    """Only articles in this category (e.g. ``"earnings"``)."""
    min_relevance: int | None = None
    """Only articles at or above this 1-10 relevance floor."""
    collapse_stories: bool = False
    """Collapse same-story coverage into one item."""

    _client: Client | None = PrivateAttr(default=None)

    def _sync_client(self) -> Client:
        if self._client is None:
            self._client = Client(api_key=self.api_key.get_secret_value() or None)
        return self._client

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
        k: int | None = None,
    ) -> list[Document]:
        articles = self._sync_client().news.iter(
            symbol=query.strip().upper() or None,
            category=self.category,
            min_relevance=self.min_relevance,
            collapse_stories=self.collapse_stories,
            max_items=k if k is not None else self.k,
        )
        return [article_to_document(article) for article in articles]

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: AsyncCallbackManagerForRetrieverRun,
        k: int | None = None,
    ) -> list[Document]:
        # A fresh client per call: AsyncClient binds to the running event loop.
        async with AsyncClient(api_key=self.api_key.get_secret_value() or None) as client:
            return [
                article_to_document(article)
                async for article in client.news.iter(
                    symbol=query.strip().upper() or None,
                    category=self.category,
                    min_relevance=self.min_relevance,
                    collapse_stories=self.collapse_stories,
                    max_items=k if k is not None else self.k,
                )
            ]
