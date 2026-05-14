"""Shared LLM factory for all agents.

Supports both OpenAI and OpenRouter APIs.
Set OPENAI_API_KEY to use OpenAI directly, or OPENROUTER_API_KEY for OpenRouter.
"""

import os

from langchain_openai import ChatOpenAI


def get_llm() -> ChatOpenAI:
    """Return a ChatOpenAI client (OpenAI or OpenRouter)."""
    # Check if using OpenAI directly
    if os.getenv("OPENAI_API_KEY"):
        return ChatOpenAI(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            openai_api_key=os.getenv("OPENAI_API_KEY"),
        )
    
    # Otherwise use OpenRouter
    return ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-4-5"),
        openai_api_key=os.getenv("OPENROUTER_API_KEY"),
        openai_api_base="https://openrouter.ai/api/v1",
    )