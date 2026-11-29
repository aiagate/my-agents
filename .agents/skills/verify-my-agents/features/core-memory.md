# 記憶層

## Sub-features

- standing memory は `DATA_DIR/memory/` の Markdown で、`SOUL.md`（読み取り専用）、
  `USER.md`、`MEMORY.md`、`PROACTIVE_PREFERENCES.md`（任意）、`daily/YYYY-MM-DD.md`、
  `notes/<slug>.md` からなる。
- `MEMORY.md` は `Facts` / `Preferences` / `Commitments` の 3 ブロックを持つ。
  更新は preamble と未知の `##` セクションを順序ごと保持し、既知ブロックだけを差し替える。
  `USER.md` と `MEMORY.md` の合計は `CORE_MEMORY_MAX_CHARS`（既定 4096）以内。
- 記憶の更新はチャット応答後の Trusted Pipeline が行う。抽出エージェントが
  `MemoryExtractionPlan`（`demotions` / `core_ops` / `user_ops` / `daily_entries` /
  `note_ops`）を返し、`MEMORY.md` / `USER.md` / `daily/` / `notes/` へアトミックに
  適用してから `memory_audit_log` と `memory_index.db` を更新する。
- 記憶の更新内容は `GET /memory/audit?limit=` で確認する。各行は `target_path` /
  `op` / `before_text` / `after_text` / `source_turn_id` / `provenance` / `reason` を持つ。
- Core Memory の降格（`demotions`）は `MEMORY.md` から snippet を削除し、
  `daily/YYYY-MM-DD.md` に `[Facts] ...` の形で追記する。
- `notes/<slug>.md` は `## <heading>` 単位で `append` / `replace` / `rewrite` /
  `delete` を適用する。slug は `^[a-z0-9][a-z0-9_-]{0,63}$`。
- Pre-turn Push はクエリの埋め込みと FTS5 trigram を RRF で融合し、
  `RECALL_TOKEN_BUDGET` とファイルあたり件数の上限でパックする。`/chat` の
  `recalled_chunk_ids` で実際に載ったチャンクを確認できる。
- Pull ツールは `memory_list` / `memory_search` / `memory_grep` / `memory_read` の 4 つ。
  これに `read_event` を加えた 5 つがチャット用ツールのすべてである。
- 埋め込み API が失敗した場合、検索は FTS5 へフォールバックせず `/chat` は 502 に
  なる。`POST /memory/reindex` は `memory_index.db` を破棄して再構築する。
- Core Memory の更新が成功すると、次に `/chat` したターンの `GET /context` の
  `stable_prefix_sha256` が変わる。`/context` は最後の Main リクエストの写しなので、
  抽出完了直後でも直近リクエストの値は変わらない。

## How to get to it (user POV)

イベントのない会話で「覚えて: 検証ランではほうじ茶が好き」と送ると、ターン後の抽出で
`MEMORY.md` の `Facts` と `daily/YYYY-MM-DD.md` に事実が入る。`GET /memory` と
`GET /memory/audit` で確認できる。

## 駆動手順

SKILL.md の Launch で `SERVER_HOST` / `SERVER_PORT` / `DATA_DIR` を決め、以後の
`curl` はすべて同じ `$SERVER_PORT` に送る。

```sh
export SERVER_HOST=127.0.0.1 SERVER_PORT=<空きポート>
DATA_DIR=<tmp> LOG_PATH=<tmp>/app.jsonl uv --project backend run my-agents & pid=$!
# /health が {"status":"ok","service":"my-agents"} を返し、kill -0 "$pid" が成功するまで待つ
curl -s -X POST "http://127.0.0.1:$SERVER_PORT/chat" \
  -H 'content-type: application/json' \
  -d '{"conversation_id":"memory-check","message":"覚えて: 検証ランでは私は緑茶が好きです。"}'
sleep 1
curl -s "http://127.0.0.1:$SERVER_PORT/memory"
curl -s "http://127.0.0.1:$SERVER_PORT/memory/audit?limit=20"
curl -s -X POST "http://127.0.0.1:$SERVER_PORT/memory/reindex"
kill -INT "$pid"
wait "$pid"    # 0
```

`GET /memory` の `memory_md` と `<tmp>/memory/MEMORY.md`、`<tmp>/memory/daily/` の
実ファイル、`/memory/audit` の provenance を証跡にする。

## Gotchas

- `/chat` の応答は記憶の保存完了を待たない。保存確認は `/memory` または
  `/memory/audit` をポーリングする。
- 確認は `GET /memory`（`conversation_id` を取らない）または実ファイルで行う。
- 決定的テストは `backend/tools/e2e_event_chat.py` の `scenario_4`（`SPEAK` 後の
  抽出）、`scenario_9`（preamble・独自セクション保持、降格、notes、再索引、recall、
  Pull ツール）、`scenario_10`（event-tainted turn の
  `provenance=user_only_tainted_turn`）で確認する。
- `DATA_DIR` を指定しないと `./data/memory/` を書く。検証では必ず tmp 側を向ける。
- `SOUL.md` はアプリから書き換えない。人格を変える検証では起動前に置く。
- `demotions` は snippet がブロック内で一意でなければ失敗する。E2E の mock は
  `Facts` の先頭 bullet を対象にする。
