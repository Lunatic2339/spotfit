"""LLM access (OpenAI through LangChain, same stack as the class practice files).

The LLM only reads language (lifestyle text) and writes language (the report).
It never produces a number the user sees: those come from scoring.py.
"""

from __future__ import annotations

import re

from .config import settings


def chat(size: str = "small"):
    """Return a ChatOpenAI model, or None when the LLM is off / has no key."""
    if not settings.llm_enabled():
        return None
    from langchain_openai import ChatOpenAI

    model = settings.model_small if size == "small" else settings.model_large
    return ChatOpenAI(model=model, temperature=0, timeout=45, max_retries=1, api_key=settings.openai_key)


_NUM = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?")


def numbers_in(text: str) -> set[float]:
    return {round(float(m.replace(",", "")), 2) for m in _NUM.findall(text or "")}


def unknown_numbers(text: str, facts: str, small_ok: int = 10) -> list[float]:
    """Numeric guardrail: numbers in `text` that do not appear in `facts`."""
    allowed = numbers_in(facts)
    return sorted(n for n in numbers_in(text) if n not in allowed and not (n.is_integer() and n <= small_ok))
