# Changelog

## 0.1.0

Initial release.

- Tools: `AlphaAINewsSearch`, `AlphaAIInsiderNews`, `AlphaAITickerSentiment`,
  `AlphaAIInsiderSummary` — sync and async, LangChain standard-tests covered.
- Retriever: `AlphaAINewsRetriever` (query = ticker symbol) for RAG pipelines.
- API key via `ALPHAI_API_KEY` env var or an explicit `api_key=...` (stored as
  a pydantic `SecretStr`).
