import pytest

from context_window import estimate_message_tokens, fit_context_window


def compose(history, sources):
    source_text = "\n".join(source["text"] for source in sources)
    return [
        {"role": "system", "content": "Answer using the supplied context."},
        *history,
        {"role": "user", "content": f"Context: {source_text}\nQuestion: explain it"},
    ]


def test_context_fit_keeps_question_and_drops_old_context_first():
    history = [
        {"role": "user", "content": "old " * 400},
        {"role": "assistant", "content": "older answer " * 400},
        {"role": "user", "content": "recent question"},
        {"role": "assistant", "content": "recent answer"},
    ]
    sources = [{"text": "relevant " * 200}, {"text": "extra " * 500}]
    messages, included_sources, usage = fit_context_window(
        history, sources, compose, context_window_tokens=1024, max_output_tokens=256
    )

    assert messages[-1]["content"].endswith("Question: explain it")
    assert included_sources == sources[:1]
    assert messages[1:3] == history[-2:]
    assert usage["input_tokens_estimate"] + usage["max_output_tokens"] <= usage["context_window_tokens"]
    assert usage["history_messages_dropped"] == 2
    assert usage["sources_dropped"] == 1


def test_context_fit_rejects_mandatory_prompt_that_exceeds_input_budget():
    long_prompt = "question " * 600

    def compose_oversized(history, sources):
        return [{"role": "user", "content": long_prompt}]

    with pytest.raises(ValueError, match="Shorten the question"):
        fit_context_window([], [], compose_oversized, 512, 128)


def test_token_estimate_counts_message_overhead():
    assert estimate_message_tokens([{"role": "user", "content": "hello"}]) > 0
