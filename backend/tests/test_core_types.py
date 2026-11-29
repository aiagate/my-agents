from datetime import UTC, datetime

import pytest
from pydantic import SecretStr, ValidationError

from my_agents.core.types import (
    AppError,
    AppErrorKind,
    AssembledContext,
    ChatMessage,
    CompactionOutput,
    CompactionState,
    ContextBudget,
    ContextBudgetReport,
    ContextSnapshot,
    ConversationCounts,
    ConversationState,
    ConversationSummary,
    CoreDemotion,
    CoreMemoryOp,
    DailyExtractionItem,
    EventAction,
    EventDecision,
    EventEnvelope,
    EventReceipt,
    EventRecord,
    EventStatus,
    IndexSyncStats,
    MemoryAccessStat,
    MemoryAuditOp,
    MemoryAuditRecord,
    MemoryBlock,
    MemoryChunk,
    MemoryExtractionPlan,
    MemoryKind,
    MemoryProvenance,
    MemorySnapshot,
    MessageOrigin,
    NormalizedHistory,
    NormalizedTurn,
    NoteUpdateOp,
    PolicyOutcome,
    ProactiveNotice,
    ProactivePolicy,
    RankedMemory,
    SoulDocument,
    StandingMemory,
    TimelineItem,
    TimelineKind,
    TurnOutcome,
    UserMemoryOp,
    redact_secrets,
)
from my_agents.core.types import (
    __all__ as exported,
)
from my_agents.shell.push import PushPayload, PushSubscription

_NOW = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)
_MESSAGE_ID = "01960000-0000-7000-8000-000000000001"
_REPLY_ID = "01960000-0000-7000-8000-000000000002"
_EVENT_ID = "01960000-0000-7000-8000-000000000003"


def _chunk() -> MemoryChunk:
    return MemoryChunk(
        chunk_id="c1",
        chunk_key="MEMORY.md#L3-L4",
        rel_path="MEMORY.md",
        kind=MemoryKind.STANDING,
        heading="Facts",
        start_line=3,
        end_line=4,
        content="## Facts\n\n- tea",
        tags=("tea",),
        occurred_at=None,
        importance=0.5,
        chunk_sha256="a" * 64,
    )


def test_redact_secrets_masks_tokens_and_url_credentials() -> None:
    raw = "key=sk-12345 url=https://alice:topsecret@example.com/v1 empty="
    redacted = redact_secrets(
        raw,
        (SecretStr(""), SecretStr("sk-12345"), SecretStr("topsecret")),
    )
    assert "sk-12345" not in redacted
    assert "topsecret" not in redacted
    assert "https://***@example.com/v1" in redacted
    assert "key=***" in redacted


def test_redact_secrets_deduplicates_sorts_and_handles_any_scheme() -> None:
    raw = (
        "long=supersecretvalue short=secret "
        "one=postgres://u:p@db/x two=https://user:p@ss@host/x "
        "three=https://host/path"
    )
    redacted = redact_secrets(
        raw,
        (
            SecretStr("secret"),
            SecretStr("supersecretvalue"),
            SecretStr("secret"),
            SecretStr(""),
        ),
    )
    assert "supersecretvalue" not in redacted
    assert "secretvalue" not in redacted
    assert redacted.count("***") == 4
    assert "postgres://***@db/x" in redacted
    assert "https://***@host/x" in redacted
    assert "https://host/path" in redacted


def test_event_decision_validation_and_immutability() -> None:
    decision = EventDecision(
        action=EventAction.SPEAK,
        message="雨が降りそうです。",
        note="rain expected",
        reason="weather_alert",
    )
    assert decision.action is EventAction.SPEAK
    assert decision.message == "雨が降りそうです。"

    with pytest.raises(
        ValidationError, match="String should have at least 1 character"
    ):
        EventDecision(action=EventAction.IGNORE, reason="")

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        EventDecision.model_validate(
            {"action": "ignore", "reason": "ok", "unexpected": True}
        )

    field_name = "reason"
    with pytest.raises(ValidationError, match="Instance is frozen"):
        setattr(decision, field_name, "mutated")


def test_memory_enums_and_aliases_have_expected_values() -> None:
    assert [block.value for block in MemoryBlock] == [
        "Facts",
        "Preferences",
        "Commitments",
    ]
    assert [kind.value for kind in MemoryKind] == ["standing", "daily", "note"]
    assert [op.value for op in MemoryAuditOp] == [
        "append",
        "replace",
        "rewrite",
        "delete",
        "demote",
        "upsert_note",
    ]
    assert [source.value for source in MemoryProvenance] == [
        "user_turn",
        "user_only_tainted_turn",
        "compaction",
        "manual",
    ]


def test_standing_memory_and_snapshot_dataclasses_construct_cleanly() -> None:
    soul = SoulDocument(name="Sora", body="# Sora\nbody")
    standing = StandingMemory(
        soul=soul,
        user_md="# USER\n",
        memory_md="# MEMORY\n",
        proactive_preferences_md="- quiet",
    )
    chunk = _chunk()
    stat = MemoryAccessStat(
        chunk_key="MEMORY.md#L3-L4", access_count=2, last_accessed_at=_NOW
    )
    ranked = RankedMemory(chunk=chunk, score=0.75)
    audit = MemoryAuditRecord(
        revision_id="r1",
        target_path="MEMORY.md",
        op=MemoryAuditOp.DEMOTE,
        before_text="old",
        after_text="new",
        source_turn_id=None,
        provenance=MemoryProvenance.MANUAL,
        reason="cleanup",
        created_at=_NOW,
    )
    compaction = CompactionState(
        conversation_id="default",
        summary_text="summary",
        compacted_until_message_id=_MESSAGE_ID,
        compacted_message_count=4,
        updated_at=_NOW,
    )
    budget = ContextBudget(
        input_budget_tokens=1000,
        compaction_trigger_tokens=700,
        recall_token_budget=200,
        core_memory_max_chars=4096,
    )
    report = ContextBudgetReport(1, 2, 3, 4, 5, 15, 1000)
    history = NormalizedHistory(
        turns=(NormalizedTurn(role="user", content="hello"),),
        leading_assistant_notes=("note",),
    )
    assembled = AssembledContext(
        stable_prefix="stable",
        rolling_summary="summary",
        normalized_history=history,
        turn_context="turn",
        event_section="events",
        recalled_memories=(ranked,),
        omitted_events=1,
        rendered_event_ids=(_EVENT_ID,),
        pending_event_count=2,
        budget=report,
    )
    counts = ConversationCounts(messages=3, events=2)
    snapshot = ContextSnapshot(
        conversation_id="default",
        epoch=1,
        stable_prefix="stable",
        stable_prefix_sha256="a" * 64,
        rolling_summary="summary",
        compacted_until_message_id=None,
        turn_context="turn",
        event_section="events",
        recalled_chunks=("c1",),
        budget=report,
        omitted_events=1,
        counts=counts,
    )
    memory_snapshot = MemorySnapshot(
        soul_name="Sora",
        user_md="# USER\n",
        memory_md="# MEMORY\n",
        proactive_preferences_md="",
        core_chars=20,
        core_max_chars=4096,
        indexed_files=3,
        indexed_chunks=9,
        embedding_model="text-embedding-3-small",
    )
    sync = IndexSyncStats(indexed_files=3, indexed_chunks=9, embedded_chunks=4)
    turn = TurnOutcome(
        conversation_id="default",
        reply="ok",
        message_id=_REPLY_ID,
        surfaced_event_ids=(_EVENT_ID,),
        recalled_chunk_ids=("c1",),
    )

    assert (soul.name, standing.user_md, standing.proactive_preferences_md) == (
        "Sora",
        "# USER\n",
        "- quiet",
    )
    assert (chunk.kind is MemoryKind.STANDING, chunk.tags, chunk.importance) == (
        True,
        ("tea",),
        0.5,
    )
    assert (stat.access_count, ranked.score) == (2, 0.75)
    assert (audit.op is MemoryAuditOp.DEMOTE, audit.source_turn_id) == (True, None)
    assert (
        compaction.compacted_until_message_id,
        compaction.compacted_message_count,
    ) == (_MESSAGE_ID, 4)
    assert (budget.recall_token_budget, report.total_tokens) == (200, 15)
    assert assembled.rendered_event_ids == (_EVENT_ID,)
    assert assembled.recalled_memories[0].chunk.chunk_id == "c1"
    assert assembled.budget.budget_tokens == 1000
    assert (snapshot.compacted_until_message_id, snapshot.counts.messages) == (
        None,
        3,
    )
    assert (
        memory_snapshot.soul_name,
        memory_snapshot.indexed_chunks,
        memory_snapshot.embedding_model,
    ) == ("Sora", 9, "text-embedding-3-small")
    assert (sync.embedded_chunks, turn.recalled_chunk_ids) == (4, ("c1",))


def test_assembled_context_defaults_to_zero_budget_and_empty_events() -> None:
    assembled = AssembledContext(
        stable_prefix="p",
        rolling_summary="",
        normalized_history=NormalizedHistory(turns=(), leading_assistant_notes=()),
        turn_context="t",
        event_section="",
        recalled_memories=(),
        omitted_events=0,
    )
    assert assembled.rendered_event_ids == ()
    assert assembled.pending_event_count == 0
    assert assembled.budget == ContextBudgetReport(0, 0, 0, 0, 0, 0, 0)


def test_conversation_and_delivery_models_construct_cleanly() -> None:
    state = ConversationState(
        conversation_id="default", epoch=2, proactive_count_today=1
    )
    summary = ConversationSummary(
        conversation_id="default",
        epoch=2,
        created_at=_NOW,
        updated_at=_NOW,
        message_count=3,
        event_count=1,
        last_message_preview="latest",
        last_message_origin=MessageOrigin.PROACTIVE,
    )
    message = ChatMessage(
        _MESSAGE_ID,
        "default",
        "assistant",
        MessageOrigin.REPLY,
        "hi",
        "evt_1",
        _NOW,
    )
    envelope = EventEnvelope(
        "evt_1",
        "default",
        "alarm",
        "sensor",
        _NOW,
        "k1",
        '{"temp":33}',
    )
    record = EventRecord(
        event_id="evt_1",
        conversation_id="default",
        idempotency_key="k1",
        name="alarm",
        source="sensor",
        occurred_at=_NOW,
        received_at=_NOW,
        status=EventStatus.COMPLETED,
        action=EventAction.SPEAK,
        reason="hot",
        note="temp 33",
        payload_json="{}",
        failure_reason="",
        surfaced_at=None,
    )
    outcome = PolicyOutcome(EventAction.NOTE, "quiet_hours")
    policy = ProactivePolicy(5, 22, 7, 15)
    subscription = PushSubscription(
        endpoint="https://push.example.com/1",
        p256dh="p256dh-value",
        auth=SecretStr("auth-secret"),
        created_at=_NOW,
        conversation_id="default",
    )
    payload = PushPayload(
        conversation_id="default",
        title="Sora",
        body="hello",
        url="/?c=default",
        tag="proactive:evt_1",
        event_id="evt_1",
    )
    timeline = TimelineItem(
        TimelineKind.TURN,
        "default",
        "hi",
        _NOW,
        _MESSAGE_ID,
        event_id="evt_1",
        origin=MessageOrigin.PROACTIVE,
    )
    reply_item = TimelineItem(
        TimelineKind.TURN, "default", "hi", _NOW, _REPLY_ID, origin=MessageOrigin.REPLY
    )
    event_item = TimelineItem(TimelineKind.EVENT, "default", "x", _NOW, _EVENT_ID)
    receipt = EventReceipt("evt_1", False, EventStatus.RECEIVED)

    assert (state.epoch, summary.last_message_preview) == (2, "latest")
    assert summary.last_message_origin is MessageOrigin.PROACTIVE
    assert (message.role, message.origin) == ("assistant", MessageOrigin.REPLY)
    assert envelope.payload_json == '{"temp":33}'
    assert (record.status, record.action) == (EventStatus.COMPLETED, EventAction.SPEAK)
    assert (outcome.action, policy.daily_cap) == (EventAction.NOTE, 5)
    assert subscription.auth.get_secret_value() == "auth-secret"
    assert "auth-secret" not in repr(subscription)
    assert (payload.tag, payload.event_id) == ("proactive:evt_1", "evt_1")
    assert (timeline.item_id, timeline.event_id, reply_item.origin) == (
        _MESSAGE_ID,
        "evt_1",
        MessageOrigin.REPLY,
    )
    assert event_item.item_id == _EVENT_ID
    assert (receipt.event_id, receipt.duplicate) == ("evt_1", False)


def test_pydantic_memory_models_accept_valid_plans() -> None:
    plan = MemoryExtractionPlan(
        demotions=(
            CoreDemotion(block=MemoryBlock.FACTS, old_text="tea", reason="not current"),
        ),
        core_ops=(
            CoreMemoryOp(
                action="append",
                block=MemoryBlock.FACTS,
                content="- coffee",
                reason="new fact",
            ),
        ),
        user_ops=(
            UserMemoryOp(
                action="replace",
                content="coffee",
                old_text="tea",
                reason="preference changed",
            ),
        ),
        daily_entries=(
            DailyExtractionItem(
                summary="likes coffee",
                quote="I drink coffee",
                tags=("drink",),
                importance=0.9,
            ),
        ),
        note_ops=(
            NoteUpdateOp(
                slug="work",
                heading="Projects",
                action="rewrite",
                content="- alpha",
                reason="updated list",
            ),
        ),
    )
    compaction = CompactionOutput(summary="summary", daily_digest="digest")
    default_item = DailyExtractionItem(summary="plain")

    assert plan.demotions[0].block is MemoryBlock.FACTS
    assert plan.core_ops[0].action == "append"
    assert plan.user_ops[0].old_text == "tea"
    assert plan.daily_entries[0].importance == 0.9
    assert plan.note_ops[0].slug == "work"
    assert (compaction.summary, compaction.daily_digest) == ("summary", "digest")
    assert (default_item.tags, default_item.quote, default_item.importance) == (
        (),
        "",
        0.5,
    )
    empty_plan = MemoryExtractionPlan()
    assert empty_plan.demotions == ()
    assert empty_plan.note_ops == ()


def test_pydantic_memory_models_reject_invalid_values() -> None:
    with pytest.raises(
        ValidationError, match="String should have at least 1 character"
    ):
        CoreDemotion(block=MemoryBlock.FACTS, old_text="", reason="r")
    with pytest.raises(
        ValidationError, match="String should have at least 1 character"
    ):
        CoreMemoryOp(action="append", block=MemoryBlock.FACTS, content="x", reason="")
    with pytest.raises(
        ValidationError, match="String should have at least 1 character"
    ):
        NoteUpdateOp(
            slug="work", heading="Projects", action="append", content="x", reason=""
        )
    with pytest.raises(ValidationError, match="Input should be a valid string"):
        CoreMemoryOp.model_validate(
            {
                "action": "append",
                "block": "Facts",
                "content": object(),
                "reason": "r",
            }
        )
    with pytest.raises(ValidationError, match="Input should be 'append'"):
        CoreMemoryOp.model_validate(
            {
                "action": "bogus",
                "block": "Facts",
                "content": "x",
                "reason": "r",
            }
        )
    with pytest.raises(ValidationError, match="less than or equal to 1"):
        DailyExtractionItem(summary="x", importance=1.5)
    with pytest.raises(ValidationError, match="greater than or equal to 0"):
        DailyExtractionItem(summary="x", importance=-0.1)
    with pytest.raises(
        ValidationError, match="String should have at least 1 character"
    ):
        CompactionOutput(summary="")
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        UserMemoryOp.model_validate(
            {"action": "append", "content": "x", "reason": "r", "unexpected": 1}
        )

    demotion = CoreDemotion(block=MemoryBlock.FACTS, old_text="tea", reason="stale")
    field_name = "old_text"
    with pytest.raises(ValidationError, match="Instance is frozen"):
        setattr(demotion, field_name, "coffee")


def test_frozen_dataclasses_reject_mutation() -> None:
    error = AppError(kind=AppErrorKind.NOT_FOUND, message="missing")
    soul = SoulDocument(name="Sora", body="# Sora")
    chunk = _chunk()
    ranked = RankedMemory(chunk=chunk, score=0.1)
    turn = NormalizedTurn(role="user", content="hi")
    history = NormalizedHistory(turns=(turn,), leading_assistant_notes=())
    attribute = "name"
    for value in (error, soul, chunk, ranked, turn, history):
        with pytest.raises(
            (AttributeError, TypeError), match="cannot assign|read-only"
        ):
            setattr(value, attribute, "mutated")

    assert (error.kind, error.message) == (AppErrorKind.NOT_FOUND, "missing")
    assert (soul.name, chunk.chunk_id, ranked.score, history.turns[0].role) == (
        "Sora",
        "c1",
        0.1,
        "user",
    )


def test_conversation_summary_proactive_notice_and_item_ids_are_immutable() -> None:
    summary = ConversationSummary(
        conversation_id="default",
        epoch=2,
        created_at=_NOW,
        updated_at=_NOW,
        message_count=3,
        event_count=1,
        last_message_preview="latest",
        last_message_origin=MessageOrigin.PROACTIVE,
    )
    notice = ProactiveNotice(
        conversation_id="default",
        speaker_name="Sora",
        content="hello",
        event_id="evt_1",
        created_at=_NOW,
    )
    item = TimelineItem(
        TimelineKind.TURN,
        "default",
        "hi",
        _NOW,
        _MESSAGE_ID,
        event_id="evt_1",
        origin=MessageOrigin.PROACTIVE,
    )

    assert (summary.epoch, summary.updated_at, summary.last_message_origin) == (
        2,
        _NOW,
        MessageOrigin.PROACTIVE,
    )
    assert (
        notice.speaker_name,
        notice.content,
        notice.event_id,
        notice.created_at,
    ) == ("Sora", "hello", "evt_1", _NOW)
    assert (item.item_id, item.origin) == (_MESSAGE_ID, MessageOrigin.PROACTIVE)
    field_name = "conversation_id"
    for frozen in (summary, notice, item):
        with pytest.raises(
            (AttributeError, TypeError), match="cannot assign|read-only"
        ):
            setattr(frozen, field_name, "mutated")


def test_all_exports_sorted_and_public() -> None:
    module = __import__("my_agents.core.types", fromlist=["__all__"])
    assert exported == sorted(exported)
    assert len(set(exported)) == len(exported)
    assert "SecretStr" in exported
    assert "CharacterPersona" not in exported
    assert "DEFAULT_PERSONA" not in exported
    assert "MemoryBlocks" not in exported
    assert "ProactiveNotice" in exported
    assert "PushPayload" not in exported
    assert "PushSubscription" not in exported
    assert all(not name.startswith("_") for name in exported)
    for name in exported:
        assert hasattr(module, name), name
