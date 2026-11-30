import math


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    weight = sum(1.2 if ord(char) > 127 else 0.28 for char in text)
    return max(1, math.ceil(weight))
