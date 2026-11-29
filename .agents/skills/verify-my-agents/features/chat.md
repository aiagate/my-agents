# チャット 1 往復

## Sub-features

- `POST /chat` に `{conversation_id, message}` を送ると 1 応答が返る。応答は
  `conversation_id` / `reply` / `message_id` / `surfaced_event_ids` /
  `recalled_chunk_ids` を持つ。
- ユーザー発話と応答が `messages` テーブルに保存され、次回の履歴に載る。
- 実行には `LLM_MODEL` / `LLM_API_KEY`（既定 `LLM_BASE_URL=https://api.openai.com/v1`）と
  埋め込み設定を使う。`EMBEDDING_MODEL` が無いと起動できない。
- `surfaced_event_ids` は実際に `event_section` へ描画した未処理 `note` の id だけを返す。
  5 件・2400 文字を超えて描画しなかった分は `surfaced_at` を付けず、そのターンの
  `GET /context` の `omitted_events` に数えて翌ターンへ繰り越す。
- `recalled_chunk_ids` は Pre-turn Push で文脈に載せた記憶チャンクの id を返す。
  索引が空なら空配列になる。
- `conversation_id` は 1〜128 文字で制御文字を含まない。違反は 422
  `invalid_conversation_id`。
- チャット用ツールは `read_event` / `memory_list` / `memory_search` / `memory_grep` /
  `memory_read` の 5 つの読み取り専用ツールだけである。`update_core_memory` は存在
  しない。記憶の更新はターン後の Trusted Pipeline が行う。
- 外部イベントを文脈に含むターンでもツール一覧は変わらない。記憶抽出は
  ユーザーメッセージだけを信頼し、アシスタントの返答を除外する。

## How to get to it (user POV)

`SERVER_HOST=127.0.0.1 SERVER_PORT=<空きポート> DATA_DIR=<tmp> LOG_PATH=<tmp>/app.jsonl uv --project backend run my-agents` で起動し、ブラウザで
`http://127.0.0.1:$SERVER_PORT/` を開いて日本語で質問を打つ。HTTP で確認する場合は
`POST /chat` を使う。

## 駆動手順

SKILL.md の Launch で `SERVER_HOST` / `SERVER_PORT` / `DATA_DIR` を決め、以後の
`curl` はすべて同じ `$SERVER_PORT` に送る。

```sh
export SERVER_HOST=127.0.0.1 SERVER_PORT=<空きポート>
DATA_DIR=<tmp> LOG_PATH=<tmp>/app.jsonl uv --project backend run my-agents & pid=$!
# /health が {"status":"ok","service":"my-agents"} を返し、kill -0 "$pid" が成功するまで待つ
curl -s -X POST "http://127.0.0.1:$SERVER_PORT/chat" \
  -H 'content-type: application/json' \
  -d '{"message":"こんにちは。このサーバが何をするものか一文で答えて。"}'
curl -s "http://127.0.0.1:$SERVER_PORT/timeline?conversation_id=default"
curl -s "http://127.0.0.1:$SERVER_PORT/context?conversation_id=default"
kill -INT "$pid"
wait "$pid"    # 0
```

`reply` が空でないこと、`/timeline` に user / reply の 2 件が載ること、
`/context` の `budget.total_tokens` が `budget_tokens` 以下であることを証跡にする。

## Gotchas

- `LLM_API_KEY` または `LLM_MODEL` が未設定だと、設定ロード自体は成功した後に
  engine 初期化で `Error:` を出して exit 1 になる（error-evidence.md）。
- `EMBEDDING_MODEL` も起動時必須。`EMBEDDING_API_KEY` を省略すると `LLM_API_KEY` を
  使うが、別プロバイダなら明示する。
- 埋め込み API が失敗すると `/chat` は 502 を返す。FTS5 だけのフォールバックはない。
- 検証では `DATA_DIR` を必ず tmp に向ける。既定の `./data` は使わない。
- 証明対象は「`reply` が空でない・stderr に Error が出ない・`/timeline` に
  メッセージが残る」で、応答品質は判定しない。
- 記憶保存は `/chat` の応答では完了しない。ターン後の非同期抽出を待つため、
  保存確認は `GET /memory` または `GET /memory/audit` をポーリングする
  （core-memory.md）。
