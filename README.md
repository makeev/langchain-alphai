# langchain-alphai

Use [AlphAI](https://alphai.io/developers#langchain) to filter stock news by
relevance, check sentiment for a specific ticker and read SEC Form 4 insider
trades in LangChain. The tools work on their own or inside an agent.

| Component | Input | Result |
|---|---|---|
| `AlphaAINewsSearch` | `symbol`, `category`, `min_relevance` | Recent articles with a 1–10 relevance score and optional per-ticker sentiment |
| `AlphaAIInsiderNews` | `symbol` | SEC Form 4 events with transaction details |
| `AlphaAITickerSentiment` | `ticker` | Seven days of news sentiment |
| `AlphaAIInsiderSummary` | `ticker` | 30 days of insider activity |
| `AlphaAINewsRetriever` | Ticker string | LangChain documents with source links |

## Install

```bash
pip install langchain-alphai
```

Requires Python 3.10+.

## Authentication

[Create a free API key](https://alphai.io/account/api-keys) and set
`ALPHAI_API_KEY` in your server environment before running the examples.
Keep the key out of source control and browser code.

## Read sentiment for one ticker

One article can cover several companies. Its relevance score applies to the
article, while each company can have a different sentiment label. This example
requests up to five recent Sanofi articles and looks up SNY by symbol.
It runs with the AlphAI key alone.

```python
import langchain_alphai as lc

symbol = "SNY"
news = lc.AlphaAINewsSearch(
    include_analysis=True
)
items = news.invoke({
    "symbol": symbol,
    "min_relevance": 7,
    "max_results": 5,
})["results"]

if not items:
    print("No matching articles.")

for item in items:
    rows = item.get(
        "ticker_analysis", []
    )
    labels = {
        r["ticker"]: r["sentiment"]
        for r in rows
    }
    score = item["relevance_score"]
    print(score, labels.get(symbol))
    print(item["title"], item["url"])
```

A missing label prints `None`. In the [Insmed and Sanofi example](https://alphai.io/developers#scoring)
one article scores 9/10, with positive sentiment for INSM and neutral sentiment
for SNY. The live feed changes as new articles arrive.

## Use the tools in an agent

The optional agent example also needs `pip install langchain langchain-anthropic`
and an `ANTHROPIC_API_KEY` in the environment.

```python
from langchain.agents import create_agent

from langchain_alphai import (
    AlphaAIInsiderNews,
    AlphaAIInsiderSummary,
    AlphaAINewsSearch,
    AlphaAITickerSentiment,
)

agent = create_agent(
    model="claude-sonnet-4-5",
    tools=[
        AlphaAINewsSearch(),
        AlphaAIInsiderNews(),
        AlphaAITickerSentiment(),
        AlphaAIInsiderSummary(),
    ],
)

agent.invoke({"messages": [("user", "Are NVDA insiders selling, and does the news explain why?")]})
```

## Filter the feed by ticker

You can override the default filters on each call.

```python
from langchain_alphai import AlphaAINewsSearch

tool = AlphaAINewsSearch(min_relevance=7)  # instance defaults, overridable per call
tool.invoke({"symbol": "NVDA", "max_results": 5})
```

```python
{
    "results": [
        {
            "uid": "788e477c66f3849b",
            "url": "https://...",
            "title": "Nvidia beats on data-center revenue",
            "summary": "Q2 revenue came in above consensus...",
            "source": "Example Wire",
            "source_domain": "example.com",
            "published_at": "2026-08-14T12:30:00+00:00",
            "tickers": ["NVDA"],
            "category": "earnings",
            "relevance_score": 8,
        }
    ]
}
```

## Read SEC Form 4 transactions

The `insider` block includes the transaction date and the insider's name.
A single filing can contain multiple trades grouped into one event.

```python
import langchain_alphai as lc

filings = lc.AlphaAIInsiderNews()
items = filings.invoke({
    "symbol": "NVDA",
    "max_results": 5,
})

for item in items["results"]:
    trade = item.get("insider")
    if trade:
        print(trade["transaction_date"])
        print(trade["insider_name"])
        print(trade["side"], trade["shares"])
        print(item["url"])
```

## Compare news sentiment and insider activity

These two tools take a `ticker` argument. They summarize different time windows.

```python
import langchain_alphai as lc

query = {"ticker": "NVDA"}

# 7 days of news sentiment
sentiment = lc.AlphaAITickerSentiment()
news = sentiment.invoke(query)
print("Bullish", news["bullish"])
print("Neutral", news["neutral"])
print("Bearish", news["bearish"])

# 30 days of SEC Form 4 activity
insiders = lc.AlphaAIInsiderSummary()
trades = insiders.invoke(query)
print("Buys", trades["buy_count"])
print("Sales", trades["sell_count"])
```

## Use the retriever for RAG

The query is a ticker symbol (crypto uses `BTC-USD`, foreign listings the Yahoo
suffix, e.g. `VOD.L`). An empty query returns the market-wide feed.

```python
import langchain_alphai as lc

retriever = lc.AlphaAINewsRetriever(
    min_relevance=7, k=5
)

# The query is a ticker symbol.
for doc in retriever.invoke("NVDA"):
    print(doc.page_content)  # Title and summary
    print(doc.metadata["relevance_score"])
    print(doc.metadata["url"])
```

## Filters

| Parameter | Where | Meaning |
|---|---|---|
| `symbol` | news + insider tools | One ticker; share-class siblings included on the insider feed |
| `category` | news tool, retriever | One of 14: `earnings`, `mergers_acquisitions`, `regulation`, `macro_economy`, `sector_analysis`, `market_movers`, `technology`, `commodities`, `crypto`, `ipo`, `geopolitics`, `insider`, `corporate_actions`, `other` |
| `min_relevance` | news + insider tools, retriever | 1-10 floor; 7+ keeps only high-signal articles |
| `collapse_stories` | news tool, retriever (constructor) | Collapse syndicated same-story coverage into one item |
| `max_results` / `k` | feed tools / retriever | Cap on returned items |
| `include_analysis` | news tool (constructor) | Include per-ticker sentiment and impact summaries where available |

## Async

In an async function, use `ainvoke` on any tool or the retriever.

```python
from langchain_alphai import AlphaAINewsSearch

await AlphaAINewsSearch().ainvoke({"symbol": "NVDA"})
```

## Rate limits

Both limits apply per account. The [Python SDK](https://pypi.org/project/alphai-sdk/)
retries rate-limited requests with backoff.

| Plan | Requests per minute | Requests per day | News archive |
|---|---:|---:|---:|
| Free | 20 | 100 | 30 days |
| Basic | 60 | 10,000 | 90 days |
| Pro | 150 | 100,000 | 180 days |

## Links

- [LangChain examples](https://alphai.io/developers#langchain)
- API reference: <https://api.alphai.io/api/schema/>
- MCP server (same feed, for MCP-speaking agents): <https://alphai.io/mcp>

AlphAI output is AI-generated financial information for research, not
investment advice — see [alphai.io/terms](https://alphai.io/terms).
