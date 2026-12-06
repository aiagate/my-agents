# my-agents

一人のキャラクターと会話を続けるための常駐サーバーです。ブラウザーから話しかけると、キャラクターは発話・リアクション・沈黙を選びます。外部の出来事や定期 HEARTBEAT を受けて自分から話すこともあります。

## 起動

Python 3.14 以降と uv が必要です。ブラウザーで会話する場合は、Node.js 24 以降で先に Web UI をビルドします。

```sh
(cd web && npm ci && npm run build)
uv --project backend sync --locked
uv --project backend run --locked my-agents
```

起動ディレクトリの `.env` または環境変数に `LLM_MODEL` と `LLM_API_KEY` を設定します。OpenAI 互換の別のサービスを使う場合は `LLM_BASE_URL` も設定します。起動後に `http://127.0.0.1:8080/` を開きます。サーバーは Ctrl-C で停止できます。

## HTTP API

| メソッドとパス | 動作 |
| --- | --- |
| `GET /health` | 稼働状態を取得 |
| `POST /chat` | `{"message":"こんにちは"}` を受け付け、保存後に `202` と `{"message_id":"..."}` を返す |
| `GET /timeline?limit=50&before=<cursor>` | ユーザー発言・キャラクター発話・リアクション・エラーを古い順に返す。既定は最新 50 件。レスポンスの `next_before` を次のリクエストの `before` に渡すと以前の履歴を取得できる。`next_before` が `null` なら最古のページ |
| `GET /stream` | SSE でタイムライン項目と稼働状態（`working` / `idle`）を配信する |
| `POST /mcp/webhooks/{server_name}` | 設定済み MCP Events サーバーから署名付き webhook を受信する |

`/stream` に `Last-Event-ID` または `?since=` で直近の UUIDv7 を渡すと、欠落分を再配信してからライブ配信に続きます。キャラクターの発話は `turn` の `origin` で `reply` と `proactive` を判別できます。受理されたユーザー発言は `origin: "user"` です。

```sh
curl -i -H 'Content-Type: application/json' -d '{"message":"こんにちは"}' http://127.0.0.1:8080/chat
curl -sS http://127.0.0.1:8080/timeline
curl -N http://127.0.0.1:8080/stream
```

## 記憶と HEARTBEAT

SQLite の `state.db` にユーザー発言・キャラクターの発話・外部の観測などの原記録を保存します。人格・ユーザーについての記憶・経験の要約は `DATA_DIR/memory/` の `SOUL.md`、`USER.md`、`MEMORY.md` にあります。これらのファイルが欠けている場合は読み込み時に初期内容で再作成します。開発時は Markdown を直接確認・編集できます。

キャラクターは判断のたびにこれらの Markdown と直近の記録を読み、必要に応じて Markdown や原記録をツールで検索します。ファイル操作には pydantic-ai-harness の FileSystem を使用し、`root_dir='/'` と `read_only_patterns=()` で記憶ディレクトリの外も読み書きできます。対話エージェントと記憶エージェントはどちらもファイルを読み書きでき、組み込みの Shell による `run_command` / `start_command` / `check_command` / `stop_command` も実行できます。秘密はエージェントにはそのまま渡し、ログには残さないようにします。記憶更新中も次の会話や記憶更新を処理できます。更新エラーが起きた場合も、すでに保存された発話はタイムラインに残ります。

HEARTBEAT は起動時と設定周期に発生し、キャラクターに内省の機会を与えます。内省中に記憶を書き換えたり、適切なタイミングで発話やリアクションを返したりできます。記憶の更新と発話は独立しており、どちらも省略できます。内省中に会話が進んだ場合は、届ける前の発話やリアクションだけを最新の記録で再検討します。

モデルは、プロンプトと検索結果に表示される原記録の参照番号を `read_record` に渡します。同じ記録にはモデルの一回の実行中に同じ正の整数が割り当てられます。SQLite と HTTP・SSE の識別子には UUIDv7 を使います。

最新40件の記録から今回のきっかけを除き、時系列順にモデルに渡します。記録と今回のきっかけは、観測やツール結果も含めて全文を渡します。記憶の Markdown も全文をモデルに渡します。

キャラクターは対話や HEARTBEAT の判断中に `schedule_reflection` で振り返りを予約できます。同じ判断で複数の予約ができ、同じ時刻とトピックの組み合わせは一度だけ保存します。ツールは SQLite への保存後に成功を返し、保存に失敗した予約は再試行できます。指定時刻が過去の場合は、同じ判断の中で修正できます。予約した振り返りは指定時刻に実行します。停止中に時刻が過ぎた予定は起動時の HEARTBEAT に含まれます。振り返りを含む判断に失敗した場合は、次の HEARTBEAT で記録済みのきっかけを使って判断を再試行します。

## 外部 MCP

`MCP_SERVERS_JSON` でサーバーを設定します。stdio のツールサーバーには `command`、必要に応じて `args` / `env` / `cwd` を渡します。HTTP には `url` と必要な `headers` を指定します。

モデルに公開する外部ツール名には、設定順に `mcp1_`、`mcp2_` などの接頭辞が付きます。

MCP Events を購読する場合は認証付き HTTPS の接続先に `events` を追加し、イベント名、購読引数、公開 HTTPS のコールバック URL を指定します。次は位置観測サービスを接続する場合の設定例です。

```json
{
  "location": {
    "url": "https://location.example/mcp",
    "headers": {"Authorization": "Bearer <token>"},
    "events": {
      "name": "location.recorded",
      "arguments": {"tid": "IP"},
      "callback_url": "https://agent.example/mcp/webhooks/location"
    }
  }
}
```

購読側は MCP のイベント一覧から webhook 配信を確認し、署名鍵を購読時に渡します。キャラクターは各観測を受け取り、必要な場合は MCP ツールをバックグラウンドで呼び出します。バックグラウンド呼び出しには MCP トランスポートの標準タイムアウトを使います。実行中の目的や結果は機密情報も含めてそのまま次の判断に渡し、ログ出力時のみ機密情報を伏せます。結果や失敗が届いた時点の文脈で次の行動を決めます。

有効期限付きの購読は期限の前に更新します。無期限の購読も、配信元で一時停止された webhook 配信を再開し、保存済みカーソルを進めるために 1 時間ごとに更新します。

## Web Push と設置

バックエンドは `/` でビルド済み UI を返します。Web Push を使う場合は `backend/tools/generate_vapid.py` で秘密鍵を生成し、`VAPID_PRIVATE_KEY` と `VAPID_SUBJECT` を設定します。PWA の通知設定から購読できます。

永続化する `DATA_DIR` を指定して常駐させます。外から接続する場合は HTTPS のリバースプロキシで Web UI と API を同一オリジンで提供し、会話の API にアクセス制御を設定します。MCP Events の受信パスは配信元が到達できるようにし、アプリが署名を検証できるように元のヘッダーと本文を転送します。

## 環境変数

| 変数 | 既定値または用途 |
| --- | --- |
| `LLM_MODEL` / `LLM_API_KEY` | 必須 |
| `LLM_BASE_URL` | `https://api.openai.com/v1` |
| `DATA_DIR` | `./data` |
| `LOG_PATH` | JSONL ログの出力先。未指定時はエラーを stderr へ出す |
| `SERVER_HOST` / `SERVER_PORT` | `127.0.0.1` / `8080` |
| `WEB_DIST_DIR` | 既定は `web/dist` |
| `TIMEZONE` | `Asia/Tokyo` |
| `HEARTBEAT_INTERVAL_SECONDS` | `900` |
| `LLM_TIMEOUT_SECONDS` / `LLM_MAX_RETRIES` | `60` / `2`。モデルリクエスト1回あたりのタイムアウト秒数とリトライ回数（ツール実行時間には適用しない） |
| `MCP_SERVERS_JSON` | 外部 MCP サーバーの定義 |
| `VAPID_PRIVATE_KEY` / `VAPID_SUBJECT` | Web Push を使う場合は両方指定。Subject は `mailto:` または `https://` |

## 検証

```sh
git config core.hooksPath .githooks
sh .githooks/pre-commit
(cd backend && uv run --locked python -m pytest)
(cd backend && uv run --locked python -m tools.e2e_event_chat)
```

E2E は一時ディレクトリで実際のコンソールアプリを起動し、模擬 OpenAI API と HTTPS の模擬 MCP サーバーへ接続します。署名付きイベント、ツール待機中の後続発言、結果到着後の発話、SSE 再配信、起動時 HEARTBEAT による無言の記憶更新、会話後の記憶更新、記憶ディレクトリ外のファイル読み取りと組み込みシェルコマンドの実行、エラー報告を確認します。実 API キーは不要です。手動の検証手順は [verify-my-agents](.agents/skills/verify-my-agents/SKILL.md) を参照してください。
