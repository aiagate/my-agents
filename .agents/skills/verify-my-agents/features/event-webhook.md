# event-webhook

loopback Webhook からイベントを受理し、独立ワーカーが 1-shot `EventDecision` 判定で
`events` 台帳へ記録し、`speak` をメインチャットへ push 通知、全イベント結果
（`speak` / `note` / `ignore` / `failed`）を SSE へ配信することを実プロセスで証明する。
スクリプト内に `MockOpenAIServer` を起動するため外部 API キーは不要。

## 手順

```sh
(cd backend && PATH="$PWD/.venv/bin:$PATH" python tools/e2e_event_chat.py)
```

スクリプトは `SERVER_HOST=127.0.0.1` と空きポートを選び、`DATA_DIR` / `LOG_PATH` /
`WEB_DIST_DIR` などを検証用 tmp に固定して継承値を捨てる。起動後に `/health` が返り、
起動ログの listening 行がそのポートを指すことまで確認してから次を順に実測する
（`web-server.md` と同じ 16 シナリオ）。SSE は `retry: 3000` と 15 秒ごとの
`: keepalive` を制御行として読み飛ばし、`data:` 行だけを item として扱う。

1. `MockOpenAIServer` と `MCP_SERVERS_JSON` でサーバを起動し、`/health`、未ビルド時の
   `/` の 404 `web_ui_not_built`、ビルド済み `WEB_DIST_DIR` の `index.html` / `sw.js` /
   `manifest.webmanifest` 配信、`/context` 初期状態（予算・`TIMEZONE` 基準の時刻・
   件数）、
   `/memory` の `Sora` / `mock-embedding` / 索引済み 3 ファイルを確認する。
2. 通常チャットと実外部 FastMCP（`diverge_associations`）呼び出し・SHA 不変を確認する。
3. mock 評価の 1500ms 遅延中に通常チャットを送り、epoch 変化で `speak` が `note` /
   `epoch_conflict` へ降格して SSE `kind="event"`（`item_id` は `event_id` と同値の
   UUIDv7）と `GET /events/{event_id}` で確認できることを検証する。カーソル付き SSE では
   チャットの後に遅れて届く古いイベントの `data:` に `id:` が付かないことも確認する。
4. 温度異常イベントからの `speak` が SSE と `/timeline` の両方で 1 件の `turn`
   （`origin="proactive"`、UUIDv7 の `item_id` と `event_id` 付き）として投影され、
   `/events/{event_id}` が `action="speak"` / `surfaced_at` を持つことを確認する。
   直後の「覚えて:」チャットで抽出が走り、`MEMORY.md` と `daily/` に事実が入る。
   `GET /context` は最後の Main リクエストの写しなので、その次のチャットで
   `stable_prefix_sha256` が更新されることを確認する。
5. 同一 `idempotency_key` の再送が `duplicate=true` で、追加の push を出さない
   ことを確認する。
6. 通常の `email.received` を送り、SSE `kind="event"`（`action="note"`）と台帳確認後、
   次回 `/chat` で `read_event` 経由参照と `surfaced_event_ids` 合流を確認する。別会話へ
   6 件の `note` を積み、`omitted_events=1`・`surfaced_event_ids` は描画した 5 件だけ・
   省略分は `surfaced_at` なしで翌ターンに繰り越すことを確認する。
7. `noise.heartbeat` の `action="ignore"` SSE 配信と `stable_prefix_sha256` 不変を確認する。
8. `work` と `default` の履歴・`idempotency_key`・`/reset` 分離を確認する。
9. 記憶層の実機確認: `MEMORY.md` の preamble と独自セクション保持、降格の `daily/`
   追記、`notes/` 更新、Pre-turn recall、Pull ツール 4 種、`memory_index.db` 削除後の
   `POST /memory/reindex` 復旧。
10. 境界偽装・bidi・制御文字の無害化と event-tainted turn。ツール一覧が 5 つの
    読み取り専用ツールのままで、抽出プロンプトにイベント本文とアシスタント返答が
    入らず、保存の provenance が `user_only_tainted_turn` になることを確認する。
11. 別会話イベントの `read_event` が `Event not found` で拒否されることを確認する。
12. 400 / 404 / 413（chunked 含む）/ 422 の入力ガードを確認する。129 文字・制御文字入りの
    `conversation_id` が `/events` / `/chat` / `/stream` / `/timeline` / `/context` /
    `/reset` で 422 `invalid_conversation_id`、128 文字は受理、空文字は `default` に
    なることを含む。`/memory` は `conversation_id` を取らず 200、`/memory/audit?limit=bad`
    は 400 `invalid_limit`。
13. `/conversations` の件数・preview・最終 origin を確認する。
14. `GET /timeline` の `limit` が末尾 N 件を昇順で返すこと、`since` / `Last-Event-ID` の
    UUIDv7 `item_id` カーソル replay と重複なし、replay 分の `id:` 付与、および UUID として
    不正または v7 以外のカーソルが 400 `invalid_since` になることを確認する。
15. `GET /push/vapid-public-key` が `{"public_key": ...}` だけを返すこと、
    `POST /push/subscriptions` が 65 byte の P-256 `p256dh` と 16 byte `auth`、資格情報・
    fragment・不正 port のない endpoint を要求して違反を 422 `invalid_subscription` に
    すること、正しい購読の 201、VAPID 署名と `aes128gcm` の実 Web Push、`410` での購読
    prune、JSON body での `DELETE /push/subscriptions` の 200 を確認する。
16. 埋め込み失敗時に `/chat` が 502 で即 fail-fast し、FTS5 フォールバックが無く、
    `mock-embedding-secret` が秘匿されることを確認する。専用の低予算サーバ
    （`COMPACTION_TRIGGER_TOKENS=60` / `CONTEXT_INPUT_BUDGET_TOKENS=4000`）で 5 往復し、
    `conversation_compactions` の行、`/context` の `rolling_summary` と
    `compacted_until_message_id`、`daily/` のダイジェストを確認する。最後に
    `MockOpenAIServer` の全 500 障害で `event_failed` SSE・`status="failed"`・`/chat`
    502・秘密秘匿・SIGINT 後の MCP 子プロセス teardown と exit 0、`SIGTERM` の `-15`、
    `SOUL.md` の厳格検証と有効な `# Persona` の `stable_prefix` 反映を確認する。

## 期待する証跡

```text
health=ok port=... openai_mock_port=...
scenario_1=ok web_ui_not_built=True sha=... budget=16000 memory_files=3 web_dist=True
scenario_2=ok baseline_and_fastmcp_ok=True
scenario_3=ok event_id=0196... reason=epoch_conflict late_event_id_omitted=True
scenario_4=ok proactive_push=True memory_after_speak=True event_id=0196... core_chars=... readonly_tools=True
scenario_5=ok idempotent=True event_id=0196...
scenario_6=ok note_surfaced=True event_id=0196... omitted_carryover=True
scenario_7=ok ignore_sse=True stable_sha_invariant=True
scenario_8=ok multi_conversation_and_reset_isolated=True
scenario_9=ok memory_chars=... custom_sections=True demotion=True notes=True reindex_files=... recall=... pull_tools=True
scenario_10=ok injection_defanged_and_tainted_turn=True provenance=user_only_tainted_turn event_id=0196... daily_chars=...
scenario_11=ok cross_conversation_read_event_denied=True
scenario_12=ok input_guards_400_404_413_422=True conversation_guard=True memory_audit_limit=True
scenario_13=ok conversations=... counts_and_preview=True
scenario_14=ok cursor_replay=True strict_cursor_400=True timeline_limit=True
scenario_15=ok web_push=True vapid_and_aes128gcm=True prune_410=True subscription_validation=True
scenario_16=ok embedding_fail_fast=True compaction_digest=True compacted_until=0196... failure_resilience_redaction_and_sigint_teardown=0 sigterm_exit=-15 soul_strict=True
```

シナリオ 16 は `SIGINT` 後の graceful shutdown で exit `0`、続けて起動した 2 台目は
`SIGTERM` で `-15`（shell では `143`。`finally: logger.close()` は走らない）になる
ことを確認する。
