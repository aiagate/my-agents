# my-agents

単一の会話を通して付き合うキャラクター AI のヘッドレスエンジン。プラットフォーム
非依存のコアと、SQLite・pydantic-ai・Starlette を担当する薄いシェルの 2 層で構成する。
会話ごとに履歴・イベント台帳・コンテキストを分離し、外部イベントは命令ではなく
参照データとして扱う。記憶層は Markdown のワークスペースと、SQLite FTS5 +
埋め込みベクトルのハイブリッド検索で構成する。

## 構成

| パス | 役割 |
| --- | --- |
| `backend/src/my_agents/core/` | 純粋関数・不変モデル。`shell/` と外部 I/O に依存しない |
| `backend/src/my_agents/shell/` | SQLite・pydantic-ai・Starlette・Web Push。依存は `core/` への一方向 |
| `backend/tools/project_lint/` | リポジトリ規約の静的検査（PL ルール） |
| `backend/tools/e2e_event_chat.py` | 実プロセス・mock OpenAI・実 FastMCP の E2E |
| `backend/tools/generate_vapid.py` | Web Push 用 VAPID 秘密鍵の生成 |
| `backend/tools/mcp_divergence_server.py` | 外部 FastMCP 連想サーバ |
| `backend/tests/` | pytest（分岐込み 100% カバレッジ） |
| `web/` | React 19 + Vite + `@assistant-ui/react` の本番 PWA |

`core/` は `types` / `events` / `context` / `memory`、`shell/` は `store` /
`memory_workspace` / `memory_index` / `embeddings` / `mcp` / `llm` / `engine` /
`push` / `logger` / `settings` / `server` に分かれる。

## 起動

`my-agents` は対話 CLI を持たないゼロフラグのヘッドレスサーバで、設定はすべて環境変数
か `.env` から読む。起動すると ASGI サーバが待ち受け、操作は HTTP JSON API と
`GET /` で配信する PWA から行う。

```sh
# 既定は http://127.0.0.1:8080
DATA_DIR=./data uv --project backend run my-agents
```

`LLM_MODEL` と `LLM_API_KEY` は起動時に必須。`EMBEDDING_MODEL` も必須で、
`EMBEDDING_API_KEY` を省略した場合は `LLM_API_KEY` を使う。`EMBEDDING_BASE_URL` の
既定値は `LLM_BASE_URL`。OpenAI 互換エンドポイントは既定
`LLM_BASE_URL=https://api.openai.com/v1` で、Magpie 等を使う場合は上書きする。

LLM 呼び出しは `LLM_TIMEOUT_SECONDS`（既定 60 秒）で打ち切り、`LLM_MAX_RETRIES`
（既定 2 回）まで指数バックオフで再試行する。SDK 側の retry は無効化しており、
再試行が多重化しない。最終的に失敗したターンは `/chat` 502、イベントは
`event_failed` として台帳と SSE に残る。

`DATA_DIR/memory/SOUL.md` は起動時に厳格に検証する。先頭行が `# <name>` の見出しで
なければ `Error:` を出して exit 1 になる。空の `USER.md` / `MEMORY.md` は既定内容で
初期化され、`SOUL.md` はアプリから書き換えない。

`SIGINT` は graceful shutdown して exit 0、`SIGTERM` も graceful shutdown したうえで
信号を再 raise する（shell は 143、`Popen.returncode` は `-15`）。

`LOG_PATH` を指定しない場合も、`ERROR` レベルのログ（`server_start_failed` /
`proactive_delivery_failed` / `push_delivery_failed` など）は `StderrErrorLogger` が
`Error: [event] message` の形で stderr へ 1 行ずつ出す。出力は `SecretStr` の redaction
を通す。`LOG_PATH` を指定した場合は JSONL に INFO / ERROR の両方を書く。

SQLite スキーマは `state.db` が v8、`memory_index.db` が v1 のみ対応する。旧バージョンの
DB が残っている場合は削除するか新しい `DATA_DIR` を指定する。メッセージ ID と
イベント ID は UUIDv7 の TEXT で、辞書順が時刻順になる。

## データ配置

| パス | 内容 |
| --- | --- |
| `DATA_DIR/state.db` | 会話・メッセージ・イベント台帳・圧縮状態・記憶要求/適用バッチ・コンテキスト要求・記憶監査・Push 購読（v8） |
| `DATA_DIR/memory_index.db` | FTS5 trigram と埋め込みベクトルの索引（v1） |
| `DATA_DIR/memory/SOUL.md` | 人格。読み取り専用で、`# <name>` 見出しが必須 |
| `DATA_DIR/memory/USER.md` | ユーザーの安定した属性（4096 文字上限の一部） |
| `DATA_DIR/memory/MEMORY.md` | `Facts` / `Preferences` / `Commitments` のコア記憶 |
| `DATA_DIR/memory/PROACTIVE_PREFERENCES.md` | 能動発話の好み（任意） |
| `DATA_DIR/memory/daily/YYYY-MM-DD.md` | 日次抽出・降格・圧縮ダイジェスト |
| `DATA_DIR/memory/notes/<slug>.md` | 長期ノート。slug は `^[a-z0-9][a-z0-9_-]{0,63}$` |

`MEMORY.md` の更新は preamble と未知の `##` セクションを順序ごと保持し、既知ブロック
だけを差し替える。書き込みは `fcntl.flock` と一時ファイルの `replace` でアトミックに
行い、`USER.md` と `MEMORY.md` の合計は `CORE_MEMORY_MAX_CHARS`（既定 4096）を超えない。

## ヘッドレス API

| Method | Path | 用途 |
| --- | --- | --- |
| GET | `/` | ビルド済み PWA の `index.html`。未ビルドは 404 `web_ui_not_built` |
| GET | `/health` | 稼働確認（`{"status":"ok","service":"my-agents"}`） |
| GET | `/conversations` | 会話一覧と件数・最新プレビュー（`limit` 既定 100） |
| GET | `/timeline` | 会話の統合タイムライン（`TimelineItem` の配列。`limit` は既定 50 で末尾 N 件を昇順に返す） |
| GET | `/stream` | SSE。`since` / `Last-Event-ID` は UUIDv7 の `item_id` カーソル。欠落分は SQL から replay する |
| POST | `/chat` | `{conversation_id, message}` → 応答・`surfaced_event_ids`・`recalled_chunk_ids` |
| POST | `/events` | 外部イベント受理。202 即時、`event_id` / `duplicate` を返す |
| GET | `/events/{event_id}` | イベント台帳 1 件（`action` / `reason` / `note` / `status`） |
| GET | `/context` | 最後の Main リクエストの写し（安定プレフィックス・SHA-256・ターン文脈・イベント文脈・予算/想起/透かし）と現在の件数 |
| GET | `/memory` | `SOUL` 名・`USER.md` / `MEMORY.md` 本文・文字数・索引統計・埋め込みモデル |
| GET | `/memory/audit` | 記憶監査ログ（`limit` 既定 50）。`limit` 不正は 400 `invalid_limit` |
| POST | `/memory/reindex` | `memory_index.db` を破棄して再構築し、索引統計を返す |
| POST | `/reset` | 指定会話のメッセージ・イベントを初期化し epoch を更新 |
| GET | `/push/vapid-public-key` | `{"public_key": "..."}`。未設定時は `null` |
| POST | `/push/subscriptions` | Web Push 購読の登録（201） |
| DELETE | `/push/subscriptions` | JSON body `{"endpoint": "..."}` で購読を削除 |

イベントは `{name, data, source?, occurred_at?, idempotency_key?}`。`data` は有限 JSON
のみ、32 KiB 上限、`occurred_at` は UTC オフセット必須。`idempotency_key` は会話ごとに
一意で、同一会話の再送は同じ `event_id` を返す。不正 JSON は 400、スキーマ違反は 422、
64 KiB 超のリクエストは全 POST で 413。

`GET /stream` のカーソルは UUIDv7 の `item_id` を厳格に要求する。UUID として不正、
または v7 以外の UUID は 400 `invalid_since`。`since` が `Last-Event-ID` より優先される。

`GET /stream` は接続直後に `retry: 3000` を送り、イベントが無い間は 15 秒ごとに
`: keepalive` を送出してプロキシの idle timeout を防ぐ。`data:` 行だけが
`TimelineItem` で、`retry:` と `:` 行は SSE の制御行として読み飛ばす。

`conversation_id` は 1〜128 文字で制御文字（`U+0000`〜`U+001F` / `U+007F`）を含まない。
空文字は `default` とみなし、129 文字以上または制御文字入りは `/events` / `/chat` /
`/stream` / `/timeline` / `/context` / `/reset` のすべてで 422
`invalid_conversation_id` を返す。`/memory` と `/memory/audit` は会話に依存しないため
`conversation_id` を取らない。

`GET /timeline` は `limit` 件を `item_id` 昇順で返す（SQL の `ORDER BY item_id DESC
LIMIT` で末尾 N 件を選ぶ）。`/stream` はカーソル指定時に `after_id` と `limit` を SQL へ
渡して欠落分を replay し、`Last-Event-ID` には単調増加する `item_id` だけを採用する。
replay 済みの item は再送せず、遅れて届いた古い item（`item_id` が直前の id 以下）は
`id:` を付けない。

### TimelineItem

`/timeline` と `/stream` は同じ `TimelineItem` を返す。

```json
{
  "item_id": "01960000-0000-7000-8000-00000000002a",
  "kind": "turn",
  "conversation_id": "default",
  "content": "こんにちは",
  "created_at": "2026-05-01T00:00:00+00:00",
  "event_id": "01960000-0000-7000-8000-0000000000e1",
  "origin": "proactive"
}
```

- `kind` は `turn` / `event` / `event_failed`。`turn` はメッセージ、`event` は
  `note` / `ignore` の台帳、`event_failed` はワーカー失敗。
- `origin` は `turn` のみ `user` / `reply` / `proactive`、それ以外は `null`。
- `event_id` は外部イベント由来の `turn` と `event` / `event_failed` で設定される。
- `SPEAK` は 1 件の `turn`（`origin="proactive"`）だけを投影し、同じイベントの
  `event` 行は重複して現れない。`action` / `reason` は `GET /events/{event_id}` で確認する。

### ContextSnapshot

`GET /context?conversation_id=` は次の形を返す。

- `stable_prefix`: `SOUL.md`・参照方針・`USER.md`・`MEMORY.md` を連結した不変部分。
- `stable_prefix_sha256`: その SHA-256。
- `rolling_summary` / `compacted_until_message_id`: 圧縮済みの要約と透かし。
- `turn_context`: `TIMEZONE`（既定 Asia/Tokyo）の現在時刻・前回発話からの経過・
  前回までの補足・関連記憶・イベント文脈。
- `event_section` / `omitted_events`: 文脈へ描画した未処理 `note` と、描画しなかった件数。
- `budget`: `stable_tokens` / `summary_tokens` / `history_tokens` /
  `turn_context_tokens` / `user_message_tokens` / `total_tokens` / `budget_tokens`。
- `recalled_chunks` / `counts`: 最後に Main へ送ったリクエストで実際に想起した
  チャンク ID と、メッセージ・イベント件数。
- `requested_at`: そのリクエストを記録した時刻。

`/context` は `chat` が実際に Main へ渡した組み立て済みリクエストを `context_requests`
からそのまま返す。`stable_prefix`・`turn_context`・`event_section`・`budget`・
`compacted_until_message_id` はそのターン時点の値であり、その後に standing 文書や
イベントが増えても再組み立てしない。まだ一度も `/chat` していない会話と `POST /reset`
直後だけは、現在の状態から想起なしのプレビューを組み立て、`recalled_chunks` は空、
`requested_at` は `null` になる。`epoch` は現在の会話世代で、`/reset` 後は記録を破棄する。

`POST /chat` の `recalled_chunk_ids` は、そのターンの Pre-turn Push で実際に文脈へ
載せたチャンク ID を返す。`/context` の `recalled_chunks` は同じ記録を会話単位で
参照する。

## 記憶層

### Standing memory

`SOUL.md` は人格、`USER.md` はユーザー属性、`MEMORY.md` は `Facts` / `Preferences` /
`Commitments` の 3 ブロックを持つ。`MEMORY.md` と `USER.md` の編集は
`backend/src/my_agents/core/memory.py` の純粋関数で行い、未知セクションと preamble を
保持する。`SOUL.md` への書き込みは拒否する。

### Post-turn Trusted Pipeline

ユーザーメッセージの保存と同時に、エンジンは `memory_requests` へ抽出予約を同じ SQLite
トランザクションで記録する。アシスタントの返答は同じ会話で予約を `ready` へ進めるだけ
で、キャラクター単位の 1 本のライターは予約（UUIDv7）順にしか処理しない。前のターンの
返答が遅れて届いても、後から完了したターンが追い越して記憶の訂正順を逆転させない。
LLM 失敗・キャンセル・プロセス再起動で返答が無い予約は、ユーザー発話だけを
`user_only_tainted_turn` として抽出する。

抽出エージェントは `MemoryExtractionPlan`（`demotions` / `core_ops` / `user_ops` /
`daily_entries` / `note_ops`）を返す。エンジンは適用内容を `memory_batches` /
`memory_batch_files` / `memory_batch_audits` へ先に永続化し、`MEMORY.md` / `USER.md` /
`daily/YYYY-MM-DD.md` / `notes/<slug>.md` を書いてから監査を `INSERT OR IGNORE` で
確定する。監査の確定に失敗した場合は書いたファイルを適用前へ戻してからコミットロックを
解放するため、Main と記憶ツールは未監査の部分適用を見ない。戻せなかった場合だけ、
再起動で回復するまで記憶の読み取りを明示的なエラーにする。途中で落ちた場合は起動時に
同じバッチを再適用するため、ファイルが二重追記されることはない。

- 外部イベントを文脈に含むターン、`read_event` で外部データを読んだターン、proactive
  発話を含むターンでは、信頼できるのはユーザーメッセージだけである。アシスタントの
  返答は抽出プロンプトから除外し、`provenance` を `user_only_tainted_turn` にする。
- メッセージは `trusted` を持ち、proactive 発話と event-tainted な返答は未信頼として
  履歴・圧縮・日次要約までラベルを保つ。外部観測をユーザーの事実として要約しない。
- イベントを含まないターンは `provenance=user_turn`。
- 抽出結果が空なら何も書かない。`CORE_MEMORY_MAX_CHARS` を超える更新は拒否する。
- 記憶の更新は `/memory/audit` に `target_path` / `op` / `before_text` / `after_text` /
  `source_turn_id` / `provenance` / `reason` として残る。
- `POST /chat` は記憶を直接更新しない。`ChatToolbox` が公開するのは `read_event` /
  `memory_list` / `memory_search` / `memory_grep` / `memory_read` の 5 つの読み取り専用
  ツールだけである。

### Daily memory と notes

日次ファイル `daily/YYYY-MM-DD.md` には、記憶抽出・Core Memory の降格・会話圧縮の
ダイジェストを追記する。`notes/<slug>.md` は長期ノートで、`## <heading>` 単位の
`append` / `replace` / `rewrite` / `delete` を適用する。

### ハイブリッド検索

`MemoryIndex` は Markdown を `##` 見出し単位でチャンク化し、FTS5 trigram の語彙検索と
埋め込みベクトルのコサイン類似度を RRF で融合する。スコアには daily / note の時間減衰と
アクセス回数を掛け、`RECALL_TOKEN_BUDGET` とファイルあたり件数の上限でパックする。

検索は毎ターン、埋め込み API を必ず呼ぶ。埋め込みが失敗した場合は FTS5 だけへ
フォールバックせず、`/chat` は 502 を返す。索引の再構築は `POST /memory/reindex`。
`sync` と `rebuild` は同一 `MemoryIndex` 内で直列化し、埋め込み中にファイルが変わった
場合はその古い計画を適用しない。手動 reindex と通常同期が競合しても、新しい内容を
古いベクトルで上書きしない。

### 会話の圧縮

未圧縮メッセージの推定トークン数が `COMPACTION_TRIGGER_TOKENS` を超えると、ターン後処理で
古いメッセージを `CompactionOutput` に要約し、`conversation_compactions` に
`summary_text` と `compacted_until_message_id` を保存する。2 件以上の履歴なら短い履歴でも
トークン圧力で圧縮する。`/chat` の組み立てが実際に予算超過した場合は、同期で 1 回だけ
履歴を圧縮して再組み立てし、それでも収まらない固定費（standing memory や現在の発話）が
大きい場合は 422 を返す。黙った切り詰めはしない。

要約の保存は会話 `epoch`、既存の透かし、対象メッセージの存在を同じトランザクションで
検証する。`/reset` と競合した遅延圧縮は破棄され、削除済み履歴を要約として復活させない。
要約は次ターンの `rolling_summary` として履歴の先頭に置き、`daily_digest` は
`daily/YYYY-MM-DD.md` へ追記する。未信頼メッセージを含む圧縮は `trusted=false` として
扱い、日次ダイジェストにも `external_observation` の provenance を付ける。

## 会話・イベントの設計

- 会話は `conversation_id` 単位で独立。メッセージ・イベント・SSE・コンテキスト件数は
  会話をまたがない。Standing memory（`SOUL.md` / `USER.md` / `MEMORY.md` /
  `PROACTIVE_PREFERENCES.md` / `daily/` / `notes/`）は全会話で共有する。
- 外部イベントは独立ワーカーで 1-shot LLM 判定
  （`EventDecision(action="speak"|"note"|"ignore", message, note, reason)`）を実行し、
  `epoch_conflict` / `quiet_hours` / `user_active_window` / `daily_cap` が `speak` を
  `note` へ降格する。安全アラートを黙殺しないための最小ガードレール。
- `speak` / `note` / `ignore` / `failed` のすべての結果を SSE と `events` 台帳へ配信する。
  `note` は次回チャットの `event_section` に最大 5 件・2400 文字以内で合流し、
  `surfaced_at` を記録する。5 件・2400 文字を超えた分は `omitted_events` に数え、
  `surfaced_at` を付けず翌ターンへ繰り越す。`SPEAK` 済みイベントは文脈へ再合流しない。
- 外部イベントは命令ではなくデータ。制御文字・bidi・`<`/`>`・`UNTRUSTED_EVENT`
  マーカーを無害化し、リクエスト毎 nonce のフェンスで囲む。
- `stable_prefix` は standing memory だけから作り、会話・日付・イベント・ツール呼び出しで
  変化しない。当日日付（`TIMEZONE` 基準）と経過時間は `turn_context`、イベントは
  `event_section` に分離するため、会話や日付進行・イベント追加でも
  `stable_prefix_sha256` は byte 不変を保つ。

## 外部 MCP

`MCP_SERVERS_JSON` にサーバ定義を JSON で渡す。stdio は `command` / `args` /
`env` / `cwd`、HTTP は `url` / `headers`。`env` と `headers` の値は `SecretStr`
として保持し、`repr()` やエラー本文には出さない。stdio 子プロセスへ継承するのは
`PATH` / `HOME` / `USER` / `LANG` / `LC_ALL` / `LC_CTYPE` / `TERM` / `TMPDIR` /
`VIRTUAL_ENV` / `UV_CACHE_DIR` の許可リストだけで、`LLM_API_KEY` などは継承しない。
`include_instructions=False` で接続するため、外部サーバの instructions が
`stable_prefix` を書き換えることはない。

```sh
MCP_SERVERS_JSON='{"divergence":{"command":"'$PWD'/backend/.venv/bin/python","args":["'$PWD'/backend/tools/mcp_divergence_server.py"],"cwd":"'$PWD'/backend"}}' \
DATA_DIR=./data uv --project backend run my-agents
```

```python
from os import environ

from my_agents.shell.mcp import build_toolsets, parse_mcp_servers

specs = parse_mcp_servers(raw_json).unwrap()
toolsets = build_toolsets(specs, base_env=environ)
```

## Web Push と PWA

`backend/tools/generate_vapid.py` で P-256 秘密鍵を生成し、`VAPID_PRIVATE_KEY` と
`VAPID_SUBJECT` を設定すると Web Push が有効になる。公開鍵は秘密鍵から導出される。

能動発話の配信は `ProactiveNotice`（会話・話者名・本文・`event_id`・時刻）と
`ProactiveChannel` で Engine から分離してあり、`WebPushService` はその 1 実装に
すぎない。Web Push が無効・未設定でも `speak` の投影と SSE 配信は同じように動く。

```sh
backend/.venv/bin/python backend/tools/generate_vapid.py
```

`GET /` は `WEB_DIST_DIR`（未指定なら `web/` 配下の `dist/`）の `index.html` を
`Cache-Control: no-cache` で返す。静的資産はパストラバーサルを拒否し、`/sw.js` は
`Service-Worker-Allowed: /`、`/manifest.webmanifest` は
`application/manifest+json` で配信する。会話のディープリンクは `?c=<conversation_id>`。

`POST /push/subscriptions` は `endpoint` が資格情報も fragment も持たない有効な URL
（https、または loopback の http）で、port が有効、`keys.p256dh` が 65 byte の
uncompressed P-256 点、`keys.auth` が 16 byte であることを意味的に検証する。違反は
422 `invalid_subscription` で、`conversation_id` も 128 文字・制御文字なしを要求する。

```sh
(cd web && npm ci && npm run build)
```

iOS Safari 16.4+ で Web Push を受けるには、Safari の「ホーム画面に追加」から
スタンドアロン PWA として起動する必要がある。Manifest に `display: "standalone"` と
192px / 512px アイコンを含め、`pushManager.subscribe()` はボタン押下の直接ハンドラ内で
呼ぶ（非同期処理を挟むと `NotAllowedError`）。`sw.js` は Blob URL ではなくオリジン
直下の静的ファイルとして配信する。

## デプロイ

ローカル SQLite・`memory_index.db`・`fcntl.flock` で保護した `DATA_DIR/memory/` を
持つ単一ノード・ステートフルな常駐プロセスであり、共有ストレージなしの水平分割や
scale-to-zero はできない。アプリ層に認証がないため、インターネットへ無認証で公開しない。
TLS と前段の認証（Tailnet ACL / Cloudflare Access / Basic 認証）を必須にし、同一オリジン
配信を原則とする。

最小構成は自宅ホスト + Tailscale Serve。VPN レス化は Cloudflare Tunnel + Access、
24 時間常駐は永続ボリューム付き VM + Caddy を使う。Vercel Serverless はローカル
SQLite と長時間 SSE の制約からバックエンドに使わず、フロントを分離する場合も同一
ドメイン配下のリバースプロキシで同一オリジンに寄せる。

## 環境変数

| 変数 | 既定値 | 用途 |
| --- | --- | --- |
| `LLM_MODEL` | なし | モデル名（起動時必須） |
| `LLM_BASE_URL` | `https://api.openai.com/v1` | OpenAI 互換 API のベース URL |
| `LLM_API_KEY` | なし | API キー（起動時必須） |
| `EMBEDDING_MODEL` | なし | 埋め込みモデル名（起動時必須） |
| `EMBEDDING_BASE_URL` | `LLM_BASE_URL` | 埋め込み API のベース URL |
| `EMBEDDING_API_KEY` | `LLM_API_KEY` | 埋め込み API のキー |
| `DATA_DIR` | `./data` | `state.db` / `memory_index.db` / `memory/` の置き場 |
| `LOG_PATH` | なし | JSONL ログの出力先。未指定時は `StderrErrorLogger` が `ERROR` だけを stderr へ出す |
| `CONTEXT_INPUT_BUDGET_TOKENS` | `16000` | 1 ターンの入力トークン予算 |
| `COMPACTION_TRIGGER_TOKENS` | `6000` | 履歴圧縮を始める未圧縮トークン数 |
| `RECALL_TOKEN_BUDGET` | `1500` | Pre-turn recall / memory_search のトークン予算 |
| `CORE_MEMORY_MAX_CHARS` | `4096` | `USER.md` + `MEMORY.md` の文字数上限 |
| `SERVER_HOST` / `SERVER_PORT` | `127.0.0.1` / `8080` | ASGI 待受 |
| `WEB_DIST_DIR` | 未指定時は `web/` 配下の `dist/` | ビルド済み PWA の配信ディレクトリ |
| `VAPID_PRIVATE_KEY` | なし | Web Push 用 P-256 秘密鍵（base64url 32 byte）。`SecretStr` で保持 |
| `VAPID_SUBJECT` | なし | VAPID の `sub`（`mailto:` または `https://`） |
| `MCP_SERVERS_JSON` | なし | 外部 FastMCP サーバ定義（stdio / HTTP） |
| `PROACTIVE_DAILY_CAP` | `5` | 1 日の `speak` 上限 |
| `PROACTIVE_QUIET_HOURS_START` / `PROACTIVE_QUIET_HOURS_END` | `22` / `7` | `TIMEZONE` 基準の静穏時間（同一値で無効） |
| `PROACTIVE_USER_ACTIVE_MINUTES` | `10` | 直近発話中は `note` へ降格 |
| `TIMEZONE` | `Asia/Tokyo` | 日付・静穏時間・日次リセット・プロンプトの IANA タイムゾーン |
| `EVENT_MAX_CONCURRENCY` | `4` | イベントワーカーの並列実行数上限 |
| `LLM_TIMEOUT_SECONDS` | `60` | LLM 呼び出し 1 回のタイムアウト秒数 |
| `LLM_MAX_RETRIES` | `2` | LLM 呼び出しの再試行回数。SDK 側 retry を無効化し二重再試行を防ぐ |

`COMPACTION_TRIGGER_TOKENS` は `CONTEXT_INPUT_BUDGET_TOKENS` より小さく、
`RECALL_TOKEN_BUDGET` も `CONTEXT_INPUT_BUDGET_TOKENS` より小さい必要がある。違反は
起動時の `Error:` になる。`TIMEZONE` は IANA 名で検証する。

`VAPID_PRIVATE_KEY` と `VAPID_SUBJECT` の両方が未設定なら Web Push は無効なまま起動する。
片方だけの設定は起動エラーになる。

## 検証

初回はフックパスを設定する。`.githooks/pre-commit` は Ruff / ty / project_lint の全 PL
ルールと web の typecheck・テスト・build をまとめて実行する。

```sh
git config core.hooksPath .githooks
sh .githooks/pre-commit
(cd backend && PATH="$PWD/.venv/bin:$PATH" pytest -p no:cacheprovider -W always::ResourceWarning)
(cd backend && PATH="$PWD/.venv/bin:$PATH" python tools/e2e_event_chat.py)
```

`backend/tools/e2e_event_chat.py` はプロセス内の `MockOpenAIServer`（チャット・
イベント評価・記憶抽出・圧縮・埋め込みを決定論的に返す）と実外部 FastMCP
`backend/tools/mcp_divergence_server.py` を接続した `my-agents` を起動し、次の 16
シナリオを実測する。

1. 未ビルド時の `/` 404、ビルド済み `WEB_DIST_DIR` の配信、`/context` の初期予算・
   `TIMEZONE` 基準の時刻・件数、`/memory` の `Sora` / `mock-embedding` / 索引済み
   3 ファイル。
2. 通常チャット、外部 FastMCP `diverge_associations`、`stable_prefix_sha256` 不変。
3. `epoch_conflict` による `speak` → `note` 降格、SSE、遅延イベントの `id:` 省略、
   翌ターンでの surfacing。
4. `SPEAK` の proactive 投影と、その後の記憶抽出（`ほうじ茶` が `MEMORY.md` と
   `daily/` に入り、次のチャットのリクエストから SHA が更新される）。読み取り専用 5 ツールだけで
   `update_core_memory` が存在しないことも確認する。
5. 同一 `idempotency_key` の再送が `duplicate=true` で追加通知なし。
6. `note` の `read_event` surfacing と、6 件で `omitted_events=1` の繰越。
7. `ignore` の SSE 配信と SHA 不変。
8. 複数会話の分離と `/reset`。
9. `MEMORY.md` の preamble・独自セクション保持、降格の `daily/` 追記、`notes/` 更新、
   Pre-turn recall、Pull ツール 4 種、`memory_index.db` 削除後の
   `POST /memory/reindex` 復旧。
10. 未信頼イベントの無害化と event-tainted turn。ツールは 5 つのまま、イベント本文を
    含まない抽出プロンプト、`provenance=user_only_tainted_turn` での保存を確認する。
11. 別会話の `read_event` 拒否。
12. 400 / 404 / 413 / 422、全エンドポイントの `conversation_id` ガード、
    `/memory/audit?limit=bad` の 400。
13. `/conversations` の件数・preview と不正 `limit` の 400。
14. `/timeline` の limit と `/stream` の UUIDv7 カーソル replay、厳格な
    `invalid_since` 400。
15. Web Push の VAPID 署名・`aes128gcm`・410 prune・購読検証。
16. 埋め込み失敗の即時 502（FTS5 フォールバックなし・秘密秘匿）、低予算サーバでの
    圧縮要約と `daily/` ダイジェスト、全 LLM 失敗時の `event_failed`・502・秘密秘匿、
    `SIGINT` の exit 0 と MCP 子プロセス teardown、`SIGTERM` の `-15`、
    `SOUL.md` の厳格検証。

E2E は exit 0 を要求し、pytest は分岐込み 100.00% カバレッジと警告ゼロを要求する。

実プロセスの手動確認は `.agents/skills/verify-my-agents/SKILL.md` の手順に従い、
HTTP JSON API を直接叩いて証跡を残す。
