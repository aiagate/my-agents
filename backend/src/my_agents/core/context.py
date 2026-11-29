import json
import math
from dataclasses import asdict

from my_agents.core.types import Record


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    weight = sum(1.2 if ord(char) > 127 else 0.28 for char in text)
    return max(1, math.ceil(weight))


def record_evidence(record: Record) -> str:
    metadata = asdict(record)
    del metadata["data_json"]
    return f"{json.dumps(metadata, ensure_ascii=False, default=str)}\nData: {record.data_json}"
