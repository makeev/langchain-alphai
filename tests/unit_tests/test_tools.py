from __future__ import annotations

from typing import Any

from alphai.models.news import RichNewsArticle
from conftest import FakeAsyncClient, FakeClient, make_article, make_insider_event

from langchain_alphai import (
    AlphaAIInsiderNews,
    AlphaAIInsiderSummary,
    AlphaAINewsSearch,
    AlphaAITickerSentiment,
)
from langchain_alphai._mapping import article_to_dict


def tool_with(tool: Any, articles: list[RichNewsArticle]) -> tuple[Any, FakeClient]:
    fake = FakeClient(articles)
    tool._client = fake
    return tool, fake


def test_article_mapping() -> None:
    data = article_to_dict(make_article())
    assert data["uid"] == "a1b2c3d4e5f60718"
    assert data["title"].startswith("Nvidia beats")
    assert "above consensus" in data["summary"]
    assert data["tickers"] == ["NVDA"]
    assert data["category"] == "earnings"
    assert data["relevance_score"] == 8
    assert data["published_at"] == "2026-08-14T12:30:00+00:00"
    assert data["source_domain"] == "example.com"
    assert "insider" not in data
    assert "ticker_analysis" not in data


def test_article_mapping_insider_block() -> None:
    data = article_to_dict(make_article(insider=make_insider_event()))
    insider = data["insider"]
    assert insider["side"] == "sell"
    assert insider["shares"] == "120000"
    assert insider["total_value_usd"] == "20557200.00"
    assert insider["is_10b5_1"] is True
    assert insider["insider_name"] == "Jensen Huang"
    assert insider["transaction_date"] == "2026-08-10"


def test_news_search_defaults(articles: list[RichNewsArticle]) -> None:
    tool, fake = tool_with(AlphaAINewsSearch(api_key="test"), articles)
    result = tool.invoke({})
    assert len(result["results"]) == 10
    call = fake.news.iter_calls[0]
    assert call == {
        "symbol": None,
        "category": None,
        "min_relevance": None,
        "collapse_stories": False,
        "max_items": 10,
    }


def test_news_search_constructor_defaults_and_overrides(
    articles: list[RichNewsArticle],
) -> None:
    tool, fake = tool_with(
        AlphaAINewsSearch(
            api_key="test", symbol="AAPL", category="earnings", min_relevance=6, max_results=5
        ),
        articles,
    )
    result = tool.invoke({"symbol": "NVDA", "min_relevance": 8, "max_results": 3})
    assert len(result["results"]) == 3
    call = fake.news.iter_calls[0]
    assert call["symbol"] == "NVDA"
    assert call["category"] == "earnings"
    assert call["min_relevance"] == 8
    assert call["max_items"] == 3


def test_news_search_include_analysis_flag(articles: list[RichNewsArticle]) -> None:
    tool, _ = tool_with(AlphaAINewsSearch(api_key="test", include_analysis=True), articles)
    result = tool.invoke({"max_results": 1})
    # Canned articles carry no ai_trading_insights, so the key stays absent —
    # the flag must not invent an empty block.
    assert "ticker_analysis" not in result["results"][0]


async def test_news_search_async(articles: list[RichNewsArticle], monkeypatch: Any) -> None:
    tool = AlphaAINewsSearch(api_key="test")
    fake = FakeAsyncClient(articles)
    monkeypatch.setattr(tool, "_async_client", lambda: fake)
    result = await tool.ainvoke({"symbol": "NVDA", "max_results": 4})
    assert len(result["results"]) == 4
    assert fake.news.iter_calls[0]["symbol"] == "NVDA"


def test_insider_news(articles: list[RichNewsArticle]) -> None:
    tool, fake = tool_with(AlphaAIInsiderNews(api_key="test"), articles)
    result = tool.invoke({"symbol": "NVDA", "min_relevance": 7, "max_results": 2})
    assert len(result["results"]) == 2
    assert fake.news.insider_calls[0] == {
        "symbol": "NVDA",
        "min_relevance": 7,
        "max_items": 2,
    }
    assert not fake.news.iter_calls


async def test_insider_news_async(articles: list[RichNewsArticle], monkeypatch: Any) -> None:
    tool = AlphaAIInsiderNews(api_key="test")
    fake = FakeAsyncClient(articles)
    monkeypatch.setattr(tool, "_async_client", lambda: fake)
    result = await tool.ainvoke({"max_results": 2})
    assert len(result["results"]) == 2
    assert fake.news.insider_calls[0]["max_items"] == 2


def test_ticker_sentiment() -> None:
    tool, fake = tool_with(AlphaAITickerSentiment(api_key="test"), [])
    result = tool.invoke({"ticker": "NVDA"})
    assert fake.symbols.sentiment_calls == ["NVDA"]
    assert result["ticker"] == "NVDA"
    assert result["bullish"] == 30
    assert result["bearish"] == 4


def test_insider_summary_decimals_are_json_safe() -> None:
    tool, fake = tool_with(AlphaAIInsiderSummary(api_key="test"), [])
    result = tool.invoke({"ticker": "NVDA"})
    assert fake.symbols.insider_calls == ["NVDA"]
    assert result["total_transactions"] == 12
    assert isinstance(result["sell_value_usd"], str)


def test_api_key_not_leaked_in_repr() -> None:
    tool = AlphaAINewsSearch(api_key="ak_live_secret")
    assert "ak_live_secret" not in repr(tool)
    assert "ak_live_secret" not in str(tool.api_key)
