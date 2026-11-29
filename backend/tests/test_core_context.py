from my_agents.core.context import estimate_tokens


def test_estimate_tokens_counts_multibyte_characters_and_handles_empty_text() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abc") == 1
    assert estimate_tokens("あいう") == 4
