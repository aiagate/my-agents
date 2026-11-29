import hashlib
import math
from datetime import UTC, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from flow_res import Ok

from my_agents.core.memory import (
    CORE_MEMORY_MAX_CHARS,
    DEFAULT_MEMORY_MD,
    DEFAULT_SOUL_MD,
    DEFAULT_USER_MD,
    append_markdown_section,
    chunk_markdown,
    core_memory_char_count,
    cosine_similarity,
    daily_rel_path,
    edit_memory_document,
    edit_note_document,
    edit_user_document,
    format_daily_compaction_digest,
    format_daily_demotions,
    format_daily_extraction,
    format_prompt_date,
    memory_kind_for_path,
    normalize_memory_rel_path,
    parse_soul,
    rank_and_pack_memories,
    validate_note_slug,
)
from my_agents.core.types import (
    AppErrorKind,
    CoreDemotion,
    CoreMemoryOp,
    DailyExtractionItem,
    MemoryAccessStat,
    MemoryBlock,
    MemoryChunk,
    MemoryKind,
    MemoryOpAction,
    MemoryProvenance,
    NoteUpdateOp,
    SoulDocument,
    UserMemoryOp,
)
from tests.helpers import assert_err

_NOW = datetime(2026, 5, 1, 9, 0, tzinfo=UTC)
_JST = timezone(timedelta(hours=9))
_REASON = "test reason"


def _core_op(
    action: MemoryOpAction,
    block: MemoryBlock,
    *,
    content: str = "",
    old_text: str = "",
) -> CoreMemoryOp:
    return CoreMemoryOp(
        action=action, block=block, content=content, old_text=old_text, reason=_REASON
    )


def _user_op(
    action: MemoryOpAction,
    *,
    content: str = "",
    old_text: str = "",
) -> UserMemoryOp:
    return UserMemoryOp(
        action=action, content=content, old_text=old_text, reason=_REASON
    )


def _note_op(
    action: MemoryOpAction,
    *,
    slug: str = "work",
    heading: str = "Projects",
    content: str = "",
    old_text: str = "",
) -> NoteUpdateOp:
    return NoteUpdateOp(
        slug=slug,
        heading=heading,
        action=action,
        content=content,
        old_text=old_text,
        reason=_REASON,
    )


def _demotion(block: MemoryBlock, old_text: str, reason: str = "stale") -> CoreDemotion:
    return CoreDemotion(block=block, old_text=old_text, reason=reason)


def _chunk(
    chunk_id: str,
    *,
    rel_path: str = "notes/a.md",
    start_line: int = 1,
    kind: MemoryKind = MemoryKind.NOTE,
    occurred_at: datetime | None = None,
    importance: float = 0.5,
    content: str | None = None,
) -> MemoryChunk:
    body = f"content {chunk_id}" if content is None else content
    return MemoryChunk(
        chunk_id=chunk_id,
        chunk_key=f"{rel_path}#L{start_line}",
        rel_path=rel_path,
        kind=kind,
        heading="",
        start_line=start_line,
        end_line=start_line,
        content=body,
        tags=(),
        occurred_at=occurred_at,
        importance=importance,
        chunk_sha256=hashlib.sha256(body.encode("utf-8")).hexdigest(),
    )


def test_parse_soul_accepts_default_and_normalizes_crlf() -> None:
    parsed = parse_soul(DEFAULT_SOUL_MD)
    assert isinstance(parsed, Ok)
    assert parsed.value.name == "Sora"
    assert parsed.value.body.startswith("# Sora\n\n")
    assert "## 対話方針" in parsed.value.body
    assert "## 安全境界" in parsed.value.body

    crlf = parse_soul("# Sora\r\n\r\nbody here\r\n")
    assert isinstance(crlf, Ok)
    assert crlf.value == SoulDocument(name="Sora", body="# Sora\n\nbody here")


def test_parse_soul_rejects_empty_and_malformed_documents() -> None:
    assert_err(
        parse_soul(" \r\n\t "),
        kind=AppErrorKind.VALIDATION,
        message_contains="Soul document is empty",
    )
    assert_err(
        parse_soul("no heading\nbody"),
        kind=AppErrorKind.VALIDATION,
        message_contains="'# <name>' heading",
    )
    assert_err(
        parse_soul("#   \nbody"),
        kind=AppErrorKind.VALIDATION,
        message_contains="heading needs a name",
    )


def test_core_memory_char_count_sums_both_documents() -> None:
    assert core_memory_char_count("", "") == 0
    assert core_memory_char_count("# USER\n", "# MEMORY\n") == 16


def test_normalize_memory_rel_path_accepts_relative_markdown() -> None:
    result = normalize_memory_rel_path("notes/deep/work.md")
    assert isinstance(result, Ok)
    assert result.value == "notes/deep/work.md"
    daily = normalize_memory_rel_path("daily/2026-05-01.md")
    assert isinstance(daily, Ok)
    assert daily.value == "daily/2026-05-01.md"


def test_normalize_memory_rel_path_rejects_unsafe_paths() -> None:
    cases = (
        ("   ", "empty"),
        ("notes\\work.md", "POSIX"),
        ("notes/\x00work.md", "control"),
        ("/notes/work.md", "relative"),
        ("notes//work.md", "non-normal"),
        ("notes/./work.md", "non-normal"),
        ("notes/../work.md", "non-normal"),
        ("notes/.hidden.md", "dot"),
        ("notes/work.txt", "'.md'"),
    )
    for rel_path, message in cases:
        assert_err(
            normalize_memory_rel_path(rel_path),
            kind=AppErrorKind.VALIDATION,
            message_contains=message,
        )


def test_memory_kind_for_path_classifies_standing_daily_and_notes() -> None:
    for rel_path in (
        "SOUL.md",
        "USER.md",
        "MEMORY.md",
        "PROACTIVE_PREFERENCES.md",
    ):
        assert memory_kind_for_path(rel_path) is MemoryKind.STANDING
    assert memory_kind_for_path("daily/2026-05-01.md") is MemoryKind.DAILY
    assert memory_kind_for_path("notes/work.md") is MemoryKind.NOTE


def test_edit_memory_document_preserves_preamble_and_unknown_sections() -> None:
    memory = "# MEMORY\n\nintro\n\n## Facts\n\n- tea\n\n## その他\n\nkeep me\n"
    appended = edit_memory_document(
        memory, (_core_op("append", MemoryBlock.FACTS, content="- coffee"),)
    )
    assert isinstance(appended, Ok)
    assert appended.value[0] == (
        "# MEMORY\n\nintro\n\n## Facts\n\n- tea\n\n- coffee\n\n## その他\n\nkeep me\n"
    )
    assert appended.value[1] == ()

    replaced = edit_memory_document(
        appended.value[0],
        (
            _core_op(
                "replace",
                MemoryBlock.FACTS,
                content="- green tea",
                old_text="- tea",
            ),
        ),
    )
    assert isinstance(replaced, Ok)
    assert "## Facts\n\n- green tea\n\n- coffee" in replaced.value[0]

    rewritten = edit_memory_document(
        replaced.value[0],
        (_core_op("rewrite", MemoryBlock.PREFERENCES, content="- calm"),),
    )
    assert isinstance(rewritten, Ok)
    assert rewritten.value[0].endswith("## Preferences\n\n- calm\n")
    assert "## その他\n\nkeep me" in rewritten.value[0]

    deleted = edit_memory_document(
        rewritten.value[0],
        (_core_op("delete", MemoryBlock.FACTS, old_text="- coffee"),),
    )
    assert isinstance(deleted, Ok)
    assert "## Facts\n\n- green tea\n\n" in deleted.value[0]
    assert "- coffee" not in deleted.value[0]


def test_edit_memory_document_noops_round_trip_default_document() -> None:
    result = edit_memory_document(DEFAULT_MEMORY_MD, ())
    assert isinstance(result, Ok)
    assert result.value == (DEFAULT_MEMORY_MD, ())

    empty = edit_memory_document("", ())
    assert isinstance(empty, Ok)
    assert empty.value == ("", ())


def test_edit_memory_document_applies_demotions_first_and_formats_them() -> None:
    memory = "# MEMORY\n\n## Facts\n\n- tea\n- coffee\n\n## Preferences\n\n- quiet\n"
    result = edit_memory_document(
        memory,
        (),
        demotions=(
            _demotion(MemoryBlock.FACTS, "- tea"),
            _demotion(MemoryBlock.PREFERENCES, "- quiet", reason="too old"),
        ),
    )
    assert isinstance(result, Ok)
    assert result.value[1] == (
        "[Facts] - tea (stale)",
        "[Preferences] - quiet (too old)",
    )
    assert result.value[0] == "# MEMORY\n\n## Facts\n\n- coffee\n\n## Preferences\n"


def test_edit_memory_document_rejects_bad_demotions() -> None:
    memory = "# MEMORY\n\n## Facts\n\n- tea\n- tea\n"
    assert_err(
        edit_memory_document(
            memory, (), demotions=(_demotion(MemoryBlock.FACTS, "   "),)
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="non-empty snippet",
    )
    assert_err(
        edit_memory_document(
            memory, (), demotions=(_demotion(MemoryBlock.FACTS, "- missing"),)
        ),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Demotion target not found",
    )
    assert_err(
        edit_memory_document(
            memory, (), demotions=(_demotion(MemoryBlock.FACTS, "- tea"),)
        ),
        kind=AppErrorKind.CONFLICT,
        message_contains="2 times",
    )


def test_edit_memory_document_rejects_duplicate_managed_sections() -> None:
    memory = "# MEMORY\n\n## Facts\n\n- tea\n\n## Facts\n\n- coffee\n"
    assert_err(
        edit_memory_document(
            memory, (_core_op("append", MemoryBlock.FACTS, content="- water"),)
        ),
        kind=AppErrorKind.CONFLICT,
        message_contains="Duplicate '## Facts'",
    )
    assert_err(
        edit_memory_document(
            memory, (), demotions=(_demotion(MemoryBlock.FACTS, "- tea"),)
        ),
        kind=AppErrorKind.CONFLICT,
        message_contains="Duplicate '## Facts'",
    )


def test_edit_memory_document_rejects_oversized_core_memory() -> None:
    assert_err(
        edit_memory_document(
            DEFAULT_MEMORY_MD,
            (_core_op("append", MemoryBlock.FACTS, content="x" * 100),),
            max_chars=40,
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="40 characters",
    )
    assert_err(
        edit_memory_document(
            DEFAULT_MEMORY_MD,
            (),
            user_md="u" * 50,
            max_chars=60,
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="60 characters",
    )


def test_edit_memory_document_reports_each_operation_error() -> None:
    memory = "# MEMORY\n\n## Facts\n\n- tea\n- tea\n"
    cases = (
        (
            _core_op("append", MemoryBlock.FACTS, content="  "),
            AppErrorKind.VALIDATION,
            "Cannot append empty text",
        ),
        (
            _core_op("replace", MemoryBlock.FACTS, content="new"),
            AppErrorKind.VALIDATION,
            "Replace needs a target snippet",
        ),
        (
            _core_op("replace", MemoryBlock.FACTS, content="", old_text="- tea"),
            AppErrorKind.VALIDATION,
            "Cannot replace with empty text",
        ),
        (
            _core_op("replace", MemoryBlock.FACTS, content="new", old_text="- missing"),
            AppErrorKind.NOT_FOUND,
            "Target not found",
        ),
        (
            _core_op("replace", MemoryBlock.FACTS, content="new", old_text="- tea"),
            AppErrorKind.CONFLICT,
            "2 times",
        ),
        (
            _core_op("rewrite", MemoryBlock.FACTS, content=" \t "),
            AppErrorKind.VALIDATION,
            "Cannot rewrite with empty text",
        ),
        (
            _core_op("delete", MemoryBlock.FACTS),
            AppErrorKind.VALIDATION,
            "Delete needs a target snippet",
        ),
        (
            _core_op("delete", MemoryBlock.FACTS, old_text="- missing"),
            AppErrorKind.NOT_FOUND,
            "Delete target not found",
        ),
        (
            _core_op("delete", MemoryBlock.FACTS, old_text="- tea"),
            AppErrorKind.CONFLICT,
            "2 times",
        ),
    )
    for op, kind, message in cases:
        assert_err(
            edit_memory_document(memory, (op,)),
            kind=kind,
            message_contains=message,
        )


def test_edit_user_document_handles_default_custom_and_missing_headers() -> None:
    appended = edit_user_document(
        DEFAULT_USER_MD, (_user_op("append", content="- tea"),)
    )
    assert isinstance(appended, Ok)
    assert appended.value == "# USER\n\n- tea\n"

    custom = edit_user_document(
        "# Me\n\n- tea\n", (_user_op("append", content="- coffee"),)
    )
    assert isinstance(custom, Ok)
    assert custom.value == "# Me\n\n- tea\n\n- coffee\n"

    headerless = edit_user_document(
        "plain text", (_user_op("append", content="- tea"),)
    )
    assert isinstance(headerless, Ok)
    assert headerless.value == "# USER\n\nplain text\n\n- tea\n"

    empty = edit_user_document("", ())
    assert isinstance(empty, Ok)
    assert empty.value == "# USER\n"


def test_edit_user_document_supports_replace_rewrite_and_delete() -> None:
    replaced = edit_user_document(
        "# USER\n\n- tea\n- coffee\n",
        (_user_op("replace", content="- green tea", old_text="- tea"),),
    )
    assert isinstance(replaced, Ok)
    assert replaced.value == "# USER\n\n- green tea\n- coffee\n"

    rewritten = edit_user_document(
        replaced.value, (_user_op("rewrite", content="- water"),)
    )
    assert isinstance(rewritten, Ok)
    assert rewritten.value == "# USER\n\n- water\n"

    deleted = edit_user_document(
        "# USER\n\n- water\n- tea\n", (_user_op("delete", old_text="- tea"),)
    )
    assert isinstance(deleted, Ok)
    assert deleted.value == "# USER\n\n- water\n"


def test_edit_user_document_propagates_errors_and_checks_budget() -> None:
    assert_err(
        edit_user_document("# USER\n", (_user_op("append", content="  "),)),
        kind=AppErrorKind.VALIDATION,
        message_contains="Cannot append empty text",
    )
    assert_err(
        edit_user_document(
            "# USER\n",
            (_user_op("rewrite", content="x" * 50),),
            max_chars=40,
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="40 characters",
    )
    assert_err(
        edit_user_document(
            "# USER\n",
            (),
            memory_md="m" * 50,
            max_chars=50,
        ),
        kind=AppErrorKind.VALIDATION,
        message_contains="50 characters",
    )


def test_validate_note_slug_accepts_and_rejects() -> None:
    valid = validate_note_slug("work_2026-a")
    assert isinstance(valid, Ok)
    assert valid.value == "work_2026-a"
    for slug in ("", "-work", "Work", "work space", "a" * 65):
        assert_err(
            validate_note_slug(slug),
            kind=AppErrorKind.VALIDATION,
            message_contains="Note slug",
        )


def test_edit_note_document_creates_and_updates_sections() -> None:
    created = edit_note_document("", _note_op("append", content="- alpha"))
    assert isinstance(created, Ok)
    assert created.value == "## Projects\n\n- alpha\n"

    existing = "# Work\n\n## Projects\n\n- alpha\n\n## Misc\n\nkeep\n"
    updated = edit_note_document(existing, _note_op("append", content="- beta"))
    assert isinstance(updated, Ok)
    assert updated.value == (
        "# Work\n\n## Projects\n\n- alpha\n\n- beta\n\n## Misc\n\nkeep\n"
    )

    replaced = edit_note_document(
        updated.value,
        _note_op("replace", content="- gamma", old_text="- alpha"),
    )
    assert isinstance(replaced, Ok)
    assert "## Projects\n\n- gamma\n\n- beta" in replaced.value

    rewritten = edit_note_document(
        replaced.value, _note_op("rewrite", content="- only")
    )
    assert isinstance(rewritten, Ok)
    assert "## Projects\n\n- only\n\n## Misc" in rewritten.value

    deleted = edit_note_document(rewritten.value, _note_op("delete", old_text="- only"))
    assert isinstance(deleted, Ok)
    assert deleted.value == "# Work\n\n## Projects\n\n## Misc\n\nkeep\n"


def test_edit_note_document_rejects_invalid_inputs() -> None:
    assert_err(
        edit_note_document("", _note_op("append", slug="Bad Slug", content="x")),
        kind=AppErrorKind.VALIDATION,
        message_contains="Note slug",
    )
    assert_err(
        edit_note_document("", _note_op("append", heading="   ", content="x")),
        kind=AppErrorKind.VALIDATION,
        message_contains="heading is empty",
    )
    duplicate = "## Projects\n\n- a\n\n## Projects\n\n- b\n"
    assert_err(
        edit_note_document(duplicate, _note_op("append", content="- c")),
        kind=AppErrorKind.CONFLICT,
        message_contains="Duplicate '## Projects'",
    )
    assert_err(
        edit_note_document("## Projects\n\n- a\n", _note_op("delete", old_text="- z")),
        kind=AppErrorKind.NOT_FOUND,
        message_contains="Delete target not found",
    )


def test_daily_rel_path_uses_target_timezone_date() -> None:
    late_utc = datetime(2026, 5, 1, 23, 30, tzinfo=UTC)
    assert daily_rel_path(late_utc, UTC) == "daily/2026-05-01.md"
    assert daily_rel_path(late_utc, _JST) == "daily/2026-05-02.md"


def test_append_markdown_section_handles_empty_and_existing_documents() -> None:
    assert append_markdown_section("", "- a", default_title="Daily") == (
        "# Daily\n\n- a\n"
    )
    assert append_markdown_section("", "- a") == "- a\n"
    assert append_markdown_section("# Daily\n\n- a\n", "- b") == (
        "# Daily\n\n- a\n\n- b\n"
    )
    assert append_markdown_section("# Daily\n", "   ") == "# Daily\n"
    assert append_markdown_section("", "  ") == ""


def test_format_daily_extraction_renders_metadata_and_optional_parts() -> None:
    items = (
        DailyExtractionItem(
            summary="likes coffee",
            quote="I drink coffee",
            tags=("drink", "morning"),
            importance=0.8,
        ),
        DailyExtractionItem(summary="lives in Tokyo"),
    )
    formatted = format_daily_extraction(
        items,
        now=_NOW,
        tz=_JST,
        source_message_ids=("m1", "m2"),
        provenance=MemoryProvenance.USER_TURN,
    )
    assert formatted == (
        "## 2026-05-01 18:00 記憶抽出\n"
        "\n"
        "- provenance: user_turn\n"
        "- source: m1, m2\n"
        "\n"
        "- likes coffee (importance: 0.80; tags: drink, morning)\n"
        "  > I drink coffee\n"
        "- lives in Tokyo (importance: 0.50)\n"
    )

    minimal = format_daily_extraction(
        (DailyExtractionItem(summary="plain"),),
        now=_NOW,
        tz=UTC,
        source_message_ids=(),
        provenance=MemoryProvenance.MANUAL,
    )
    assert minimal == (
        "## 2026-05-01 09:00 記憶抽出\n\n- provenance: manual\n\n- plain "
        "(importance: 0.50)\n"
    )
    assert (
        format_daily_extraction(
            (),
            now=_NOW,
            tz=UTC,
            source_message_ids=(),
            provenance=MemoryProvenance.MANUAL,
        )
        == ""
    )


def test_format_daily_demotions_and_compaction_digest() -> None:
    assert format_daily_demotions((), now=_NOW, tz=UTC) == ""
    assert format_daily_demotions(
        ("[Facts] - tea (stale)", "[Preferences] - quiet (old)"),
        now=_NOW,
        tz=_JST,
    ) == (
        "## 2026-05-01 18:00 Core Memory 降格\n"
        "\n"
        "- [Facts] - tea (stale)\n"
        "- [Preferences] - quiet (old)\n"
    )
    assert (
        format_daily_compaction_digest(
            "   ", now=_NOW, tz=UTC, conversation_id="default"
        )
        == ""
    )
    assert format_daily_compaction_digest(
        "digest body", now=_NOW, tz=UTC, conversation_id="default"
    ) == ("## 2026-05-01 09:00 会話ダイジェスト (default)\n\ndigest body\n")


def test_chunk_markdown_splits_by_headings_with_line_numbers_and_tags() -> None:
    text = "# Top\n\nintro #intro\n\n## Work\n\n- alpha #work\n- beta\n"
    chunks = chunk_markdown("notes/work.md", text, tz=UTC)
    assert len(chunks) == 2
    first, second = chunks
    assert (first.heading, first.start_line, first.end_line) == ("", 1, 3)
    assert first.content == "# Top\n\nintro #intro"
    assert first.tags == ("intro",)
    assert first.kind is MemoryKind.NOTE
    assert first.occurred_at is None
    assert first.importance == 0.5
    assert first.chunk_key == "notes/work.md#L1-L3"
    assert first.chunk_sha256 == hashlib.sha256(first.content.encode()).hexdigest()
    assert first.chunk_id == hashlib.sha256(first.chunk_key.encode()).hexdigest()
    assert (second.heading, second.start_line, second.end_line) == ("Work", 5, 8)
    assert second.tags == ("work",)
    assert second.content == "## Work\n\n- alpha #work\n- beta"


def test_chunk_markdown_splits_long_sections_on_line_boundaries() -> None:
    text = "## A\n\nline one\nline two\nline three"
    chunks = chunk_markdown("notes/a.md", text, tz=UTC, max_chunk_chars=14)
    assert [chunk.content for chunk in chunks] == [
        "## A\n\nline one",
        "line two",
        "line three",
    ]
    assert [(chunk.start_line, chunk.end_line) for chunk in chunks] == [
        (1, 3),
        (4, 4),
        (5, 5),
    ]
    assert {chunk.heading for chunk in chunks} == {"A"}


def test_chunk_markdown_handles_empty_and_zero_budget() -> None:
    assert chunk_markdown("notes/a.md", "", tz=UTC) == ()
    assert chunk_markdown("notes/a.md", "  \n\n ", tz=UTC) == ()
    chunks = chunk_markdown("notes/a.md", "a\n\nb", tz=UTC, max_chunk_chars=0)
    assert [chunk.content for chunk in chunks] == ["a", "b"]


def test_chunk_markdown_parses_daily_dates_in_timezone() -> None:
    chunks = chunk_markdown("daily/2026-05-01.md", "## Day\n\n- note", tz=_JST)
    assert chunks[0].kind is MemoryKind.DAILY
    assert chunks[0].occurred_at == datetime(2026, 4, 30, 15, 0, tzinfo=UTC)
    invalid = chunk_markdown("daily/2026-13-40.md", "## Day\n\n- note", tz=UTC)
    assert invalid[0].occurred_at is None
    assert invalid[0].kind is MemoryKind.DAILY


def test_cosine_similarity_handles_edge_cases() -> None:
    assert cosine_similarity((), (1.0,)) == 0.0
    assert cosine_similarity((1.0,), ()) == 0.0
    assert cosine_similarity((1.0, 2.0), (1.0,)) == 0.0
    assert cosine_similarity((0.0, 0.0), (1.0, 1.0)) == 0.0
    assert cosine_similarity((1.0, 0.0), (0.0, 1.0)) == 0.0
    assert cosine_similarity((1.0, 0.0), (1.0, 0.0)) == 1.0
    assert math.isclose(cosine_similarity((1.0, 2.0), (2.0, 4.0)), 1.0)


def test_rank_and_pack_combines_fts_and_vector_ranks() -> None:
    chunks = {"a": _chunk("a"), "b": _chunk("b", rel_path="notes/b.md")}
    fts_only = rank_and_pack_memories(
        ("a", "b"),
        (),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
    )
    assert [item.chunk.chunk_id for item in fts_only] == ["a", "b"]

    vector_only = rank_and_pack_memories(
        (),
        (("a", 0.1), ("b", 0.9)),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
    )
    assert [item.chunk.chunk_id for item in vector_only] == ["b", "a"]

    combined = rank_and_pack_memories(
        ("a", "unknown"),
        (("unknown", 1.0), ("a", 0.5)),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
    )
    assert [item.chunk.chunk_id for item in combined] == ["a"]
    assert math.isclose(combined[0].score, (1 / 61) + (1 / 62))


def test_rank_and_pack_excludes_standing_by_default() -> None:
    standing = _chunk("standing", rel_path="MEMORY.md", kind=MemoryKind.STANDING)
    note = _chunk("note", rel_path="notes/a.md")
    chunks = {"standing": standing, "note": note}
    default = rank_and_pack_memories(
        ("standing", "note"),
        (),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
    )
    assert [item.chunk.chunk_id for item in default] == ["note"]
    included = rank_and_pack_memories(
        ("standing", "note"),
        (),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
        exclude_standing=False,
    )
    assert [item.chunk.chunk_id for item in included] == ["standing", "note"]


def test_rank_and_pack_applies_decay_importance_and_access_boost() -> None:
    old_daily = _chunk(
        "old",
        rel_path="daily/2026-03-02.md",
        kind=MemoryKind.DAILY,
        occurred_at=_NOW - timedelta(days=60),
    )
    new_daily = _chunk(
        "new",
        rel_path="daily/2026-05-01.md",
        kind=MemoryKind.DAILY,
        occurred_at=_NOW,
    )
    ancient_note = _chunk(
        "ancient",
        rel_path="notes/old.md",
        kind=MemoryKind.NOTE,
        occurred_at=_NOW - timedelta(days=180),
    )
    undated_note = _chunk("undated", rel_path="notes/undated.md")
    important = _chunk("important", rel_path="notes/imp.md", importance=1.0)
    accessed = _chunk("accessed", rel_path="notes/acc.md")
    stats = {
        accessed.chunk_key: MemoryAccessStat(
            chunk_key=accessed.chunk_key, access_count=3, last_accessed_at=_NOW
        )
    }

    def score(chunk: MemoryChunk, stats_map: dict[str, MemoryAccessStat]) -> float:
        packed = rank_and_pack_memories(
            (chunk.chunk_id,),
            (),
            {chunk.chunk_id: chunk},
            stats_map,
            now=_NOW,
            token_budget=100,
            estimate_tokens=len,
        )
        return packed[0].score

    old_score = score(old_daily, {})
    new_score = score(new_daily, {})
    assert math.isclose(old_score, (1 / 61) * 0.25)
    assert math.isclose(new_score, 1 / 61)
    assert math.isclose(score(ancient_note, {}), (1 / 61) * 0.5)
    assert math.isclose(score(undated_note, {}), 1 / 61)
    assert math.isclose(score(important, {}), (1 / 61) * 1.3)
    assert math.isclose(score(accessed, stats), (1 / 61) * (1 + 0.15 * math.log1p(3)))


def test_rank_and_pack_enforces_per_file_cap_and_token_budget() -> None:
    first = _chunk("first", rel_path="notes/a.md", start_line=1, content="aaaa")
    second = _chunk("second", rel_path="notes/a.md", start_line=2, content="bbbb")
    third = _chunk("third", rel_path="notes/a.md", start_line=3, content="c")
    other = _chunk("other", rel_path="notes/b.md", content="dddd")
    chunks = {
        "first": first,
        "second": second,
        "third": third,
        "other": other,
    }
    capped = rank_and_pack_memories(
        ("first", "second", "third", "other"),
        (),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
    )
    assert [item.chunk.chunk_id for item in capped] == ["first", "second", "other"]

    budgeted = rank_and_pack_memories(
        ("first", "second", "other"),
        (),
        chunks,
        {},
        now=_NOW,
        token_budget=5,
        estimate_tokens=len,
    )
    assert [item.chunk.chunk_id for item in budgeted] == ["first"]

    continue_after_skip = rank_and_pack_memories(
        ("first", "second", "third"),
        (),
        chunks,
        {},
        now=_NOW,
        token_budget=5,
        estimate_tokens=len,
        max_per_file=3,
    )
    assert [item.chunk.chunk_id for item in continue_after_skip] == ["first", "third"]

    zero_cap = rank_and_pack_memories(
        ("first",),
        (),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
        max_per_file=0,
    )
    assert zero_cap == ()


def test_rank_and_pack_breaks_ties_by_path_and_line() -> None:
    fts_chunk = _chunk("fts", rel_path="notes/b.md", start_line=1)
    vector_chunk = _chunk("vector", rel_path="notes/a.md", start_line=2)
    chunks = {"fts": fts_chunk, "vector": vector_chunk}
    packed = rank_and_pack_memories(
        ("fts",),
        (("vector", 0.4),),
        chunks,
        {},
        now=_NOW,
        token_budget=100,
        estimate_tokens=len,
    )
    assert [item.chunk.chunk_id for item in packed] == ["vector", "fts"]
    assert packed[0].score == packed[1].score


def test_rank_and_pack_returns_empty_for_no_candidates() -> None:
    assert (
        rank_and_pack_memories(
            (),
            (),
            {},
            {},
            now=_NOW,
            token_budget=100,
            estimate_tokens=len,
        )
        == ()
    )


def test_core_memory_max_chars_is_documented_budget() -> None:
    assert CORE_MEMORY_MAX_CHARS == 4096


def test_format_prompt_date_uses_utc_by_default_and_respects_timezone() -> None:
    value = datetime(2026, 5, 1, 20, 0, tzinfo=UTC)
    assert format_prompt_date(value) == "2026-05-01"

    tokyo = ZoneInfo("Asia/Tokyo")
    before_midnight = datetime(2026, 5, 1, 14, 59, tzinfo=UTC)
    after_midnight = datetime(2026, 5, 1, 15, 0, tzinfo=UTC)
    assert format_prompt_date(before_midnight, tokyo) == "2026-05-01"
    assert format_prompt_date(after_midnight, tokyo) == "2026-05-02"
