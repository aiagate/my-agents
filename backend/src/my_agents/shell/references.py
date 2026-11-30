import json
from dataclasses import asdict
from typing import NewType

from my_agents.core.types import Record

RecordId = NewType("RecordId", str)

RECORD_REFERENCE_INSTRUCTIONS = (
    "Original records use positive integer references for this model run. "
    "Use a record_id, related_id, or active-work origin from the prompt or search_records "
    "as the record_id argument to read_record. "
    "Use descriptive text when writing memory or scheduling follow-up work for future runs."
)


class References[Id]:
    def __init__(self) -> None:
        self._numbers: dict[Id, int] = {}
        self._ids: dict[int, Id] = {}

    def intern(self, original_id: Id) -> int:
        number = self._numbers.get(original_id)
        if number is None:
            number = len(self._ids) + 1
            self._numbers[original_id] = number
            self._ids[number] = original_id
        return number

    def resolve(self, number: int) -> Id | None:
        if type(number) is not int:
            return None
        return self._ids.get(number)

    def copy(self) -> References[Id]:
        references: References[Id] = References()
        references._numbers = self._numbers.copy()
        references._ids = self._ids.copy()
        return references


def record_evidence(record: Record, references: References[RecordId]) -> str:
    metadata = asdict(record)
    del metadata["data_json"]
    del metadata["content"]
    metadata["record_id"] = references.intern(RecordId(record.record_id))
    if record.related_id is not None:
        metadata["related_id"] = references.intern(RecordId(record.related_id))
    metadata["content"] = record.content
    return f"{json.dumps(metadata, ensure_ascii=False, default=str)}\nData: {record.data_json}"
