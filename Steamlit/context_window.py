"""Conservative token estimates and context-window packing for RAG prompts."""

from __future__ import annotations

import math
from collections.abc import Callable


def estimate_tokens(text: str) -> int:
    """Estimate tokens conservatively without requiring a model-specific tokenizer."""
    return math.ceil(len(text.encode("utf-8")) / 3)


def estimate_message_tokens(messages: list[dict]) -> int:
    return 2 + sum(
        4 + estimate_tokens(str(message["role"])) + estimate_tokens(str(message["content"]))
        for message in messages
    )


def fit_context_window(
    history: list[dict],
    sources: list[dict],
    compose_messages: Callable[[list[dict], list[dict]], list[dict]],
    context_window_tokens: int,
    max_output_tokens: int,
) -> tuple[list[dict], list[dict], dict[str, int]]:
    """Keep the current prompt, then the best-fit sources and newest history in budget."""
    input_budget = context_window_tokens - max_output_tokens
    if input_budget <= 0:
        raise ValueError("The context window must leave room for both input and the answer.")

    selected_sources: list[dict] = []
    selected_history: list[dict] = []
    messages = compose_messages(selected_history, selected_sources)
    input_tokens = estimate_message_tokens(messages)
    if input_tokens > input_budget:
        raise ValueError(
            f"The instructions and current question need about {input_tokens:,} input tokens, "
            f"but only {input_budget:,} are available. Shorten the question or increase the context window."
        )

    for source in sources:
        candidate = selected_sources + [source]
        candidate_messages = compose_messages(selected_history, candidate)
        candidate_tokens = estimate_message_tokens(candidate_messages)
        if candidate_tokens <= input_budget:
            selected_sources = candidate
            messages = candidate_messages
            input_tokens = candidate_tokens

    history_pairs = [history[index:index + 2] for index in range(0, len(history), 2)]
    for pair in reversed(history_pairs):
        candidate_history = pair + selected_history
        candidate_messages = compose_messages(candidate_history, selected_sources)
        candidate_tokens = estimate_message_tokens(candidate_messages)
        if candidate_tokens <= input_budget:
            selected_history = candidate_history
            messages = candidate_messages
            input_tokens = candidate_tokens

    return messages, selected_sources, {
        "context_window_tokens": context_window_tokens,
        "input_tokens_estimate": input_tokens,
        "max_output_tokens": max_output_tokens,
        "history_messages_used": len(selected_history),
        "history_messages_dropped": len(history) - len(selected_history),
        "sources_used": len(selected_sources),
        "sources_dropped": len(sources) - len(selected_sources),
    }
