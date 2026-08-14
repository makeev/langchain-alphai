from __future__ import annotations

from alphai.models.news import RichNewsArticle
from conftest import FakeClient
from langchain_core.documents import Document

from langchain_alphai import AlphaAINewsRetriever


def retriever_with(
    articles: list[RichNewsArticle], **kwargs: object
) -> tuple[AlphaAINewsRetriever, FakeClient]:
    retriever = AlphaAINewsRetriever(api_key="test", **kwargs)  # type: ignore[arg-type]
    fake = FakeClient(articles)
    retriever._client = fake  # type: ignore[assignment]
    return retriever, fake


def test_query_is_treated_as_ticker(articles: list[RichNewsArticle]) -> None:
    retriever, fake = retriever_with(articles, min_relevance=7, k=5)
    docs = retriever.invoke("nvda")
    assert len(docs) == 5
    call = fake.news.iter_calls[0]
    assert call["symbol"] == "NVDA"
    assert call["min_relevance"] == 7
    assert call["max_items"] == 5


def test_empty_query_means_whole_feed(articles: list[RichNewsArticle]) -> None:
    retriever, fake = retriever_with(articles)
    retriever.invoke("  ")
    assert fake.news.iter_calls[0]["symbol"] is None


def test_k_override_on_invoke(articles: list[RichNewsArticle]) -> None:
    retriever, fake = retriever_with(articles, k=10)
    docs = retriever.invoke("NVDA", k=3)
    assert len(docs) == 3
    assert fake.news.iter_calls[0]["max_items"] == 3


def test_document_mapping(articles: list[RichNewsArticle]) -> None:
    retriever, _ = retriever_with(articles, k=1)
    doc = retriever.invoke("NVDA")[0]
    assert isinstance(doc, Document)
    assert doc.page_content.startswith("Article 0")
    assert "above consensus" in doc.page_content
    assert doc.metadata["tickers"] == ["NVDA"]
    assert doc.metadata["relevance_score"] == 8
    assert "summary" not in doc.metadata
