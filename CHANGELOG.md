# Changelog

## 0.1.1 — 2026-09-13

- Brand spelling in the package metadata and docs is now `AlphAI`, the form on
  the logo. Class names are unchanged — they are the published API.

## 0.1.0

Initial release.

- Tools: `AlphaAINewsSearch`, `AlphaAIInsiderNews`, `AlphaAITickerSentiment`,
  `AlphaAIInsiderSummary` — sync and async, LangChain standard-tests covered.
- Retriever: `AlphaAINewsRetriever` (query = ticker symbol) for RAG pipelines.
- API key via `ALPHAI_API_KEY` env var or an explicit `api_key=...` (stored as
  a pydantic `SecretStr`).
