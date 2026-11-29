# サーバ起動（ゼロフラグ）

## Sub-features

- `my-agents` は CLI フラグも位置引数も持たない。設定は `LLM_MODEL` / `LLM_API_KEY` /
  `EMBEDDING_MODEL` / `DATA_DIR` / `LOG_PATH` / `SERVER_HOST` / `SERVER_PORT` などの
  環境変数か `.env` で渡す。
- `LOG_PATH` を指定すると、起動時に空ファイルを 0600 で作り、以後 JSONL を追記する:
  - LLM 呼び出し成功: `chat_completed` / `event_evaluated` / `memory_extracted` /
    `history_compacted`（INFO、1 呼び出し 1 行）
  - lifespan 起動失敗（MCP 接続失敗時）: `server_start_failed`（ERROR）
- `LOG_PATH` を指定しない場合、ログファイルは作られない。代わりに
  `StderrErrorLogger` が `ERROR` だけを `Error: [event] message` の形で stderr へ
  1 行ずつ出す（`SecretStr` の redaction を通す）。
- `LOG_PATH` に書けないパスを指定すると `Error: cannot open log file: ...` で exit 1。
- `DATA_DIR` は `state.db` / `memory_index.db` / `memory/` の置き場。DB パスの個別
  上書きはない。`DATA_DIR/memory/` には `SOUL.md` / `USER.md` / `MEMORY.md` と
  `daily/` / `notes/` が作られる。
- `SOUL.md` は先頭行が `# <name>` の見出しでなければ
  `Error: Soul document needs a '# <name>' heading.` で exit 1。空文字も拒否する。
- `TIMEZONE`（既定 `Asia/Tokyo`）は IANA 名で検証し、不正なら `Error:` + exit 1。
  `COMPACTION_TRIGGER_TOKENS` < `CONTEXT_INPUT_BUDGET_TOKENS` と
  `RECALL_TOKEN_BUDGET` < `CONTEXT_INPUT_BUDGET_TOKENS` も起動時に検証する。
- `EVENT_MAX_CONCURRENCY`（既定 4）はイベントワーカーの並列数、
  `LLM_TIMEOUT_SECONDS`（既定 60）と `LLM_MAX_RETRIES`（既定 2）は LLM 呼び出しの
  打ち切りと指数バックオフ再試行を制御する。SDK 側 retry は無効。
- `/stream` は接続直後に `retry: 3000`、待機中は 15 秒ごとに `: keepalive` を送る。
- 起動するとそのまま ASGI サーバが待ち受ける。停止は `SIGINT`（exit 0）または
  `SIGTERM`（shell は 143、`Popen.returncode` は `-15`）。

## How to get to it (user POV)

シェルから `DATA_DIR=<tmp> LOG_PATH=<tmp>/app.jsonl uv --project backend run my-agents`
を実行する。サーバが listen するため、`/health` を確認して `SIGINT` で止める（exit 0）。

## Driving it manually

`exit` を stdin に流してもサーバは終了しない（stdin を読まない）。SKILL.md の
Launch 手順で `SERVER_HOST` / `SERVER_PORT` / `DATA_DIR` / `LOG_PATH` を決め、
`$SERVER_PORT` と `$pid` を使って駆動する。手動で実行して Evidence に保存:

    export SERVER_HOST=127.0.0.1 SERVER_PORT=<空きポート>
    DATA_DIR=<tmp> LOG_PATH=<tmp>/app.jsonl uv --project backend run my-agents &
    pid=$!
    # /health が {"status":"ok","service":"my-agents"} を返し、kill -0 "$pid" が成功するまで待つ
    curl -s "http://127.0.0.1:$SERVER_PORT/health"
    curl -s "http://127.0.0.1:$SERVER_PORT/memory"
    kill -INT "$pid"; wait "$pid"      # 0
    # 正常な LLM 呼び出し後は <tmp>/app.jsonl に chat_completed / event_evaluated が増える

stdout/stderr と exit code（SIGINT 0 / SIGTERM 143）を
`artifacts/verify/<run-id>/server.txt` に保存する。`LOG_PATH` の検証は起動時の
設定エラー（error-evidence.md）でも行える。

## Gotchas

- `LOG_PATH` は設定ロード成功後に開く。設定ロード失敗ではログファイル自体が
  作られない。
- `LOG_PATH` に書けないパスを渡すと `Error:` で exit 1。ログを黙って捨てる
  フォールバックはない。
- `SIGINT` は graceful shutdown で exit 0。`SIGTERM` も graceful shutdown するが
  信号を再 raise するため shell では 143、`Popen.returncode` は `-15`。`SIGTERM`
  では `backend/src/my_agents/shell/server.py` の `finally: logger.close()` と stdout の flush が走らない
  （JSONL は毎行 flush されるので通常は残る）。
- `LOG_PATH` を指定しなければログファイルは作られない。検証で
  「ログが出ない」を失敗と誤認しないよう、必ず明示する。
- 実行ごとに `DATA_DIR` を分ける。同じ `DATA_DIR` を共有すると前回の会話・イベント・
  記憶が証跡に混ざる。
- `EMBEDDING_MODEL` が無いと `Error: EMBEDDING_MODEL is required to build the
  embedding provider.` で exit 1。`LLM_MODEL` / `LLM_API_KEY` だけでは起動しない。
