"""Convert alphai-sdk response models into JSON-friendly dicts and Documents.

Every article on the AlphaAI feed already carries an AI enrichment layer
(per-ticker impact analysis, a category, a 1-10 relevance score), so nothing
here scores or interprets — it only maps SDK models into shapes LangChain
tools and retrievers return.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any

from alphai.models import RichNewsArticle
from langchain_core.documents import Document
from pydantic import BaseModel


def _plain(value: object) -> object:
    """Convert SDK field values into JSON-friendly values."""
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    return value


def _enum_str(value: object) -> str:
    return str(getattr(value, "value", value))


def model_to_plain_dict(model: BaseModel) -> dict[str, Any]:
    """Dump a pydantic model with JSON-safe values (Decimal/date -> str)."""
    return model.model_dump(mode="json")


def article_to_dict(article: RichNewsArticle, include_analysis: bool = False) -> dict[str, Any]:
    """Flatten one article into the dict shape the tools return."""
    original = article.original
    enrichment = article.enrichment
    result: dict[str, Any] = {
        "uid": original.uid,
        "url": original.url,
        "title": original.title,
        "summary": original.summary,
        "source": original.source,
        "source_domain": original.source_domain,
        "published_at": _plain(original.time_published),
        "tickers": list(enrichment.tickers),
        "category": _enum_str(enrichment.category),
        "relevance_score": enrichment.relevance_score,
    }
    if article.sources_count is not None:
        result["sources_count"] = article.sources_count
    if include_analysis:
        insights = enrichment.ai_trading_insights
        if insights is not None and insights.ticker_analysis:
            result["ticker_analysis"] = [
                {
                    "ticker": analysis.ticker,
                    "sentiment": (
                        _enum_str(analysis.impact_analysis.sentiment)
                        if analysis.impact_analysis is not None
                        and analysis.impact_analysis.sentiment is not None
                        else None
                    ),
                    "summary": (
                        analysis.impact_analysis.summary
                        if analysis.impact_analysis is not None
                        else ""
                    ),
                }
                for analysis in insights.ticker_analysis
            ]
    if article.insider is not None:
        event = article.insider
        result["insider"] = {
            "side": event.side,
            "transaction_code": event.transaction_code,
            "shares": _plain(event.shares),
            "avg_price_usd": _plain(event.avg_price_usd),
            "total_value_usd": _plain(event.total_value_usd),
            "is_10b5_1": event.is_10b5_1,
            "insider_name": event.insider_name,
            "insider_title": event.insider_title,
            "is_officer": event.is_officer,
            "is_director": event.is_director,
            "is_ten_percent_owner": event.is_ten_percent_owner,
            "transaction_date": _plain(event.transaction_date),
        }
    return result


def article_to_document(article: RichNewsArticle) -> Document:
    """Map one article to a Document: title + summary as content, the rest as metadata."""
    data = article_to_dict(article)
    summary = str(data.pop("summary"))
    title = str(data["title"])
    content = "\n\n".join(part for part in (title.strip(), summary.strip()) if part)
    return Document(page_content=content, metadata=data)
