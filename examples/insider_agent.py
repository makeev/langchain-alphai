"""Agent that cross-reads insider trades against the news for one ticker.

Needs ALPHAI_API_KEY (free at https://alphai.io/developers), an Anthropic key,
and `pip install langchain langchain-anthropic`.

    python examples/insider_agent.py NVDA
"""

from __future__ import annotations

import sys

from langchain.agents import create_agent

from langchain_alphai import (
    AlphaAIInsiderNews,
    AlphaAIInsiderSummary,
    AlphaAINewsSearch,
    AlphaAITickerSentiment,
)


def main() -> None:
    symbol = sys.argv[1] if len(sys.argv) > 1 else "NVDA"

    agent = create_agent(
        model="claude-sonnet-4-5",
        tools=[
            AlphaAINewsSearch(min_relevance=6),
            AlphaAIInsiderNews(),
            AlphaAITickerSentiment(),
            AlphaAIInsiderSummary(),
        ],
    )

    result = agent.invoke(
        {
            "messages": [
                (
                    "user",
                    f"Are {symbol} insiders net buying or selling over the last month, "
                    "and does recent news sentiment agree with what they're doing? "
                    "Note which sales were pre-planned 10b5-1.",
                )
            ]
        }
    )
    print(result["messages"][-1].content)


if __name__ == "__main__":
    main()
