# 会話履歴とコンテキスト

## Sub-features

- `messages` と `events` は `conversation_id` ごとに独立。メッセージ・イベント・SSE・
  コンテキスト件数は会話をまたがない。`SOUL.md` / `USER.md` / `MEMORY.md` / `daily/` /
  `notes/` は全会話で共有する。
- `GET /timeline?conversation_id=&limit=` は会話メッセージとイベント台帳を統合した
  `TimelineItem`（`item_id` / `kind` / `conversation_id` / `content` / `created_at` /
  `event_id` / `origin`）を返す。`limit` は既定 50 で、SQL で末尾 N 件を選んで
  `item_id` 昇順に並べる（欠落しない replay 用）。`/stream` は接続直後に
  `retry: 3000`、待機中は 15 秒ごとに `: keepalive` を送り、`data:` 行だけが item に
  なる。`SPEAK` は 1 件の `turn` だけを投影し、
  `action` / `reason` は含まない（`GET /events/{event_id}` で確認する）。
- `GET /context?conversation_id=` は `stable_prefix` と SHA-256、
  `rolling_summary`、`compacted_until_message_id`、`TIMEZONE` 基準の
  `turn_context`、`event_section`、`omitted_events`、`budget`、`counts`、
  最後の Main リクエストの `recalled_chunks` / `requested_at` を返す。`/chat` が実際に
  渡した組み立て済みリクエストをそのまま返し、その後に standing 文書やイベントが
  増えても再組み立てしない。`/chat` 前と `/reset` 後だけは現在の状態から
  プレビューし、`recalled_chunks=[]` / `requested_at=null`。
- `budget` は `stable_tokens` / `summary_tokens` / `history_tokens` /
  `turn_context_tokens` / `user_message_tokens` / `total_tokens` /
  `budget_tokens` を持つ。合計が `CONTEXT_INPUT_BUDGET_TOKENS` を超えるターンは
  1 回だけ履歴圧縮を試し、それでも固定費で超える場合は 422 になる。`/context` の
  `budget` と `compacted_until_message_id` は最後のリクエスト時点の値である。
- `conversation_id` は 1〜128 文字で制御文字を含まない。空文字は `default` とみなし、
  違反は `/events` / `/chat` / `/stream` / `/timeline` / `/context` / `/reset` の
  すべてで 422 `invalid_conversation_id` になる。`/memory` と `/memory/audit` は
  会話に依存しないため `conversation_id` を取らない。
- 履歴操作は HTTP API と `POST /reset?conversation_id=` のみ。スラッシュコマンドはない。
- SQLite スキーマは `state.db` v8（`conversations` / `messages` / `events` /
  `push_subscriptions` / `conversation_compactions` / `memory_access_stats` /
  `memory_audit_log` / `memory_requests` / `memory_batches` /
  `memory_batch_files` / `memory_batch_audits` / `context_requests`）と
  `memory_index.db` v1。`messages.message_id` と
  `events.event_id` は UUIDv7 の TEXT で、`SPEAK` の本文は `messages` の
  `origin="proactive"` 行と `source_event_id` で紐づく。
- 未圧縮メッセージの推定トークン数が `COMPACTION_TRIGGER_TOKENS` を超えると、ターン後
  処理が古いメッセージを `CompactionOutput` に要約し、`conversation_compactions` に
  `summary_text` と `compacted_until_message_id` を保存する。保存は `epoch`・既存の
  透かし・対象メッセージの存在を同一トランザクションで検証し、`/reset` 後に遅れて
  完了した圧縮は破棄する。要約は次ターンの `rolling_summary` になり、
  `daily_digest` は `daily/YYYY-MM-DD.md` へ追記する。

## 駆動手順

SKILL.md の Launch で `SERVER_HOST` / `SERVER_PORT` / `DATA_DIR` を決め、以後の
`curl` はすべて同じ `$SERVER_PORT` に送る。`POST /chat` を同じ `conversation_id` に
複数回送り、`GET /timeline`、`GET /context`、`POST /reset` を比較して、
`counts.messages` と `stable_prefix_sha256` の挙動を記録する。

```sh
export SERVER_HOST=127.0.0.1 SERVER_PORT=<空きポート>
DATA_DIR=<tmp> LOG_PATH=<tmp>/app.jsonl uv --project backend run my-agents & pid=$!
# /health が {"status":"ok","service":"my-agents"} を返し、kill -0 "$pid" が成功するまで待つ
curl -s -X POST "http://127.0.0.1:$SERVER_PORT/chat" -H 'content-type: application/json' -d '{"conversation_id":"c","message":"青葉港の旅程"}'
curl -s "http://127.0.0.1:$SERVER_PORT/timeline?conversation_id=c"
curl -s "http://127.0.0.1:$SERVER_PORT/context?conversation_id=c"
curl -s -X POST "http://127.0.0.1:$SERVER_PORT/reset?conversation_id=c"
kill -INT "$pid"
wait "$pid"    # 0
```

## Gotchas

- 会話の操作はすべて HTTP API。スラッシュコマンドや対話 CLI は存在しない。
- `stable_prefix_sha256` は `GET /context` が返す最後の Main リクエスト時点の値で、
  standing memory（`SOUL.md` / `USER.md` / `MEMORY.md`）が変わらなければ、会話ターン
  進行・日付変更・外部イベント追加・外部ツール呼び出しでは変化しない。記憶抽出が
  `MEMORY.md` を書き換えた場合、その値は次に `/chat` したターンのリクエストから変わる。
- スキーマは `state.db` v8 / `memory_index.db` v1。旧バージョンは起動時に拒否される
  ため、検証時は新しい `DATA_DIR` を指定する。
- `POST /reset` はメッセージとイベントを削除し、epoch を進める。Standing memory は
  会話をまたいで共有されるため削除されない。
- 圧縮は非同期のターン後処理で走る。直後の `GET /context` がまだ空でも、
  `conversation_compactions` の行ができるまで待つ。
