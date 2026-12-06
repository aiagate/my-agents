---
name: verify-my-agents
description: Verifies the my-agents headless server end to end. Use when checking the chat API, memory layer, startup, error reporting, the Web UI, HEARTBEAT, or MCP wiring.
---

# verify-my-agents

ヘッドレスサーバーを通常の起動経路で操作し、利用者が観測できる結果を確認する。対象別の確認方法は [機能マップ](features/README.md) を参照する。

## 決定的な検証

リポジトリルートで次を実行する。E2E は一時ディレクトリにデータを置き、空きポートで `my-agents`、模擬 OpenAI 互換 API、HTTPS の模擬 MCP サーバーを起動する。実サービスの認証情報は不要。

```sh
run_dir="artifacts/verify/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run_dir"
(cd backend && uv run --locked python -m tools.e2e_event_chat) >"$run_dir/e2e.txt" 2>&1
result=$?
cat "$run_dir/e2e.txt"
echo "exit=$result"
test "$result" -eq 0
```

E2E は `/health`、起動時 HEARTBEAT による無言の記憶更新、MCP Events の購読と署名検証、MCP ツールの実行中に受け付けた発言、結果到着後の文脈、SSE 再配信、会話後の Markdown 更新とその失敗、記憶ディレクトリ外の読み取り・組み込みシェル実行、モデル障害、SIGINT 後の終了を確認する。

## 手動起動

実モデルや PWA を確認する場合は `LLM_MODEL` と `LLM_API_KEY` を環境変数または起動ディレクトリの `.env` に設定する。Web UI には `(cd web && npm ci && npm run build)` でビルドした資産を使う。

```sh
run_dir="artifacts/verify/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$run_dir/tmp"
export DATA_DIR="$PWD/$run_dir/tmp"
export LOG_PATH="$DATA_DIR/app.jsonl"
export SERVER_HOST=127.0.0.1
export SERVER_PORT="$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1", 0)); print(s.getsockname()[1]); s.close()')"
PYTHONUNBUFFERED=1 uv --project backend run --locked my-agents >"$run_dir/server.txt" 2>&1 &
pid=$!
```

PID が起動中で、`server.txt` の listening 行が指定したポートを指し、`GET /health` が `{"status":"ok","service":"my-agents"}` を返すことを確認する。接続先の MCP 設定を使う場合は、検証用の接続先と callback を明示する。空のデータディレクトリには既定の Markdown が作られる。

## 証跡と終了

- HTTP のコマンド、ステータス、レスポンス、ログを `artifacts/verify/<run-id>/` に残す。Markdown の変更を検証する場合は変更前後の差分を残す。
- 手動起動したプロセスへ `kill -INT "$pid"` を送り、`wait "$pid"` の終了コード 0 を記録する。失敗した反復でも停止まで行う。
- スナップショットとログを証跡へ移してから検証用の `tmp/` を片付ける。実データの `DATA_DIR` は使わない。
