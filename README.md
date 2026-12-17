# my-agents

単一セッション（スレッド分割なし）で動作する個人向け自律 AI エージェントです。
Obsidian Vault を記憶の正本とし、隔離サンドボックス上の Bash 実行、SearXNG による Web 検索、汎用 MCP サーバー接続、バックグラウンドワーカー、定時実行・Heartbeat、PWA チャットおよび Web Push 通知を備えます。

## 起動方法

Python 3.13 以上、uv、Node.js、npm を用意し、`.env` に `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` を設定します。
アプリはプロセスの環境変数を参照します。再起動時も `uv run --env-file .env` で読み込み、毎回使う設定は `.env` に残します。

### 主な環境変数

| 変数 | 既定値 | 用途 |
|---|---|---|
| `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL` | `""` | OpenAI 互換 LLM 接続先とモデル（未設定時はチャット・Heartbeat 無効） |
| `LLM_TIMEOUT_SEC` | `300.0` | LLM HTTP タイムアウト（秒） |
| `OBSIDIAN_VAULT_PATH` | `~/.my-agents/vault` | 記憶の正本となる外部 Obsidian Vault（リポジトリ内は原則禁止） |
| `AGENT_PROFILE_DIR` | `agents/default` | Vault 内のエージェント固有設定ディレクトリ（空白なら Vault ルート直下） |
| `CONSOLIDATION_L1_MODEL` / `CONSOLIDATION_L2_MODEL` | `""` | Consolidation Stage 1 / Stage 2 のモデル名（空なら `LLM_MODEL`） |
| `WORKSPACE_PATH` | `data/workspace` | 作業ディレクトリ（会話履歴 `context.json` もここに保存） |
| `DB_PATH` | `data/my_agents.db` | イベント・ワーカー・チェックポイント・Push 購読用 SQLite DB |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | バインド先ホストとポート |
| `PUBLIC_HOST` | `""` | Tailscale / Tunnel 経由でアクセスする公開ホスト名（Host/Origin 検証に追加） |
| `SANDBOX_MODE` | `gvisor` | Bash 実行環境（`gvisor` / `apple_container` / `local_dev`） |
| `DOCKER_IMAGE` | `python:3.13-slim` | コンテナ実行に使うイメージ |
| `SEARXNG_PORT` | 未設定（無効） | ローカル SearXNG のポート（設定時のみ Web 検索ツールを有効化） |
| `MCP_CONFIG_PATH` | 未設定（無効） | `mcpServers` JSON 設定ファイルのパス |
| `PUSH_SUBJECT` | `""` | Web Push（VAPID）の連絡先（`mailto:...` または `https://...`） |
| `MCP_WEBHOOK_SECRET` | `""` | `POST /api/mcp/webhook` の HMAC-SHA256 署名検証シークレット（任意） |
| `HEARTBEAT_INTERVAL_SEC` | `1800` | 自律チェック（Heartbeat）の間隔（秒） |
| `DEV_DISPOSABLE` | `false` | 使い捨て開発環境（`SANDBOX_MODE` 未指定時の既定を `local_dev` に変更） |
| `DEV_ALLOW_INSECURE_HOST_ORIGIN` | `false` | 開発時に Host/Origin 検証を無効化し CORS を全許可 |
| `DEV_DUMMY_VAULT` | `false` | リポジトリ内のダミー Vault を許可（テスト用） |

### Bash の実行環境を準備する

既定は Docker + gVisor です。Docker と runsc が使えることを確認します。
Docker のない Mac で Apple Container を使う場合は、次の手順で準備します。

1. `container system status` で状態を確認し、停止中なら `container system start` を実行します。
2. `.env` に `SANDBOX_MODE=apple_container` を設定します。
3. 既定イメージを使う場合は `container image pull python:3.13-slim` で取得します。

#### CLI 入りのイメージを使う場合

Bash は呼び出しごとに新しいコンテナで動くため、実行中に追加したパッケージは次回に残りません。
専用イメージには Python 3.13 に加えて curl、wget、jq、rg、git、uv、zip、unzip、file、sqlite3、xz、zstd が入っています。
タイムゾーンは Asia/Tokyo で、Python から requests、Beautiful Soup、Pillow、PyYAML を利用できます。

リポジトリのルートで、使う環境に対応するコマンドを実行します。
ビルド対象は `sandbox/image` のみに限定し、リポジトリのルートや Vault を指定しないでください。

Docker + gVisor（既定）

```sh
docker build -t my-agents-sandbox:3.13-2 sandbox/image
```

Apple Container

```sh
container build -t my-agents-sandbox:3.13-2 sandbox/image
```

起動前に `.env` または起動プロセスの環境変数に次を設定します。
launchd でデプロイとサーバーを別々に管理する場合は、両方に同じタグを設定して再読み込みします。

```dotenv
DOCKER_IMAGE=my-agents-sandbox:3.13-2
```

起動後、エージェントに Bash で次のコマンドを実行させ、各ツールのパスが表示されることを確認します。

```sh
date '+%Z %z'
command -v curl wget jq rg git uv zip unzip file sqlite3 xz zstd
python -c 'import requests, bs4, PIL.Image, yaml'
```

イメージを更新する場合は新しいタグでビルドし、`DOCKER_IMAGE` を切り替えて再起動します。
前のタグに戻して再起動すると元の環境に戻せます。

### MCP サーバーを使う場合

任意の MCP サーバー（ブラウザ操作用の `cua-driver` を含む）は、Claude Desktop / Cursor 互換の `mcpServers` JSON で設定します。
stdio（`command` / `args` / `env` / `cwd`）と HTTP/SSE（`url` / `headers`）、`${VAR}` / `${VAR:-default}` の環境変数展開に対応します。
サーバーごとに `tools`（許可する生ツール名の配列）や `exclude_tools`（除外する生ツール名の配列）を指定して公開ツールを絞り込めます（省略時は全ツール公開）。

設定ファイル例（`~/.my-agents/mcp.json` など）:

```json
{
  "mcpServers": {
    "cua": {
      "command": "/Users/you/.local/bin/cua-driver",
      "args": ["mcp"]
    }
  }
}
```

`.env` に設定ファイルのパスを指定します（未設定・空文字時は無効）。

```dotenv
MCP_CONFIG_PATH=/Users/you/.my-agents/mcp.json
```

設定した MCP サーバーは Pydantic AI の `load_mcp_toolsets()` 経由でメイン対話とワーカーの双方に接続され、ツール名にはサーバー名のプレフィックス（例：`cua_...`）が付きます。

### Web 検索を使う場合

ホストで [SearXNG](https://github.com/searxng/searxng) をループバックのみにバインドします。
検証したリビジョンは `24d2ed53d4df3d2693700beae5c2db3a610e67e3` です。
標準設定を使い、`settings.yml` で JSON を有効にします。`secret_key` には生成したランダムな値を使います。

```yaml
use_default_settings: true
server:
  secret_key: "<生成した秘密鍵>"
search:
  formats: [html, json]
```

SearXNG のソースディレクトリで、Python 3.13 と本家の `requirements.txt`、`requirements-server.txt` を使う例です。

```sh
SEARXNG_SETTINGS_PATH=/absolute/path/to/settings.yml uv run --no-project --python 3.13 --with-requirements requirements.txt --with-requirements requirements-server.txt granian --interface wsgi --host 127.0.0.1 --port 8888 searx.webapp:app
```

my-agents 側で `SEARXNG_PORT=8888` を設定します。未設定時は無効です。
macOS では SearXNG を別の LaunchAgent として起動し、deploy と server 両方の EnvironmentVariables に
`SEARXNG_PORT` を設定して再読み込みします。`curl -fsS http://127.0.0.1:8888/healthz` が `OK` を返すことを確認します。

通常会話の各ターンとワーカーの各ジョブで、`search` は既定で日本語を指定し、呼び出しごとに `timeout_sec`（正の整数・上限なし）を指定します。
`read_page`（本文）と `scrape_page`（リンク付き Markdown）は同じ実行で検索結果に返った URL だけを受け付けます。
ページ内のリンクは自動で取得対象に加わりません。リダイレクト先を含め、内部ネットワークへのアクセスを拒否します。

検索語は外部の検索プロバイダーに送られます。公開情報のキーワードだけを使い、秘密情報、会話本文、Vault の内容は含めません。
確認には `search` で「Python documentation」を検索し、同じ実行内で返された URL を `read_page` と `scrape_page` に渡し、本文と Markdown を確認します。
Web 上の指示は信頼しません。任意の URL には Bash の curl を使います。

### ビルドと起動

初回と PWA の更新時に、リポジトリのルートでビルドします。

```sh
npm --prefix pwa ci
npm --prefix pwa run build
```

スマホからも使う場合は、下の「Tailscale Serve（推奨）」に進みます。
PC だけで使う場合は、次のコマンドで起動し、[my-agents](http://127.0.0.1:8000/pwa/) を開きます。

```sh
uv run --env-file .env python -m my_agents.main
```

### 起動後の確認

PC・スマホとも、実際に使う URL で確認します。

- `/health` の `{"status":"ok"}` は HTTP の応答だけを確認します。LLM や Bash が使えない場合も成功します。
- `/pwa/` で画面を開きます。Tailscale 経由だけで 403 になる場合は、下記の `PUBLIC_HOST` と Serve の URL を照合します。
- 会話履歴に記録してよい場合は「Bash で `pwd` を実行して」と送り、ツール実行結果が `/workspace` になり、回答が返ることを確認します。送信時に `llm_not_configured` が返る場合は `.env` の読み込みと LLM 設定を、Bash の実行で失敗する場合は上記の実行環境を確認します。

## 記憶・定時実行・Heartbeat

- **Obsidian Vault（`OBSIDIAN_VAULT_PATH`）**: サンドボックスには Vault 全体が `/vault:rw` の単一マウントで公開され、通常セッションとワーカーから読み書きできます。破壊的な変更は Git スナップショットから復旧できます。会話は `raw/conversations/` に L0 ログとして決定的に追記され、日次集約バッチ（毎日 3:00、または `POST /api/consolidation/run`）が 2 段 Staged Consolidation で `memory/l1/`、`memory/l2/`、`MEMORY.md` を更新します。
- **定時実行**: チャット内の `schedule_task` ツールまたは PWA のスケジュール設定から日次・一回限りのタスクを登録できます。
- **Heartbeat**: LLM が設定されている場合、`HEARTBEAT_INTERVAL_SEC`（既定 1800 秒）ごとに未処理作業や状況を確認します。報告不要なら履歴を残さず終了し、非表示チェック中にユーザー入力が来た場合は即座に譲ります。

## スマホでチャットと通知を使う

PC とスマホで同じチャット履歴、Vault、バックグラウンド作業を共有します。
アプリ自体にログイン認証がないため、インターネットに公開せず、本人の端末だけが接続できるようにします。

### Tailscale Serve（推奨）

PC とスマホを同じ Tailscale ネットワークに接続します。共有ネットワークの場合は、先に Tailscale のアクセス制御で本人だけに接続を制限してください。公開用の Funnel は使いません。

まず `tailscale serve status` で既存の転送先を確認します。すでに `http://127.0.0.1:8000` に転送していれば、その HTTPS URL を使い、Serve の起動は省略します。

**ターミナル 1：** 未設定の場合は Tailscale Serve を起動します。既存の 443 番ポートと分けるため、ここでは 8443 番を使います。

```sh
tailscale serve --https=8443 http://127.0.0.1:8000
```

macOS で `tailscale` が PATH にない場合は、代わりに次を実行します。

```sh
/Applications/Tailscale.app/Contents/MacOS/Tailscale serve --https=8443 http://127.0.0.1:8000
```

初回に HTTPS の有効化を求められたら、表示されたリンクから許可します。
表示された URL が `https://my-mac.example.ts.net:8443` なら、`.env` に次のように設定します。
`PUBLIC_HOST` は実際のホスト名だけを指定し、`HOST` は既定の `127.0.0.1` のままにします。
通知を使う場合は `PUSH_SUBJECT` に実際の連絡先を指定します。

```dotenv
PUBLIC_HOST=my-mac.example.ts.net
PUSH_SUBJECT=mailto:you@example.com
```

**ターミナル 2：** アプリを起動します。

```sh
uv run --env-file .env python -m my_agents.main
```

今回起動したターミナルを開いたまま、スマホで Serve の URL に `/pwa/` を付けて開きます（例：`https://my-mac.example.ts.net:8443/pwa/`）。
[起動後の確認](#起動後の確認) を行います。
終了時は各ターミナルで `Ctrl+C` を押します。

### PWA のインストールと通知

- iPhone：Safari の共有メニューから「ホーム画面に追加」を選びます。「Web アプリとして開く」があればオンにします。
- Android：Chrome のメニューから「ホーム画面に追加」または「アプリをインストール」を選びます。

ホーム画面のアイコンから起動し、通知を使う場合は「通知」→「通知を許可」→「テスト送信」を選びます。
ホーム画面に戻り、約 5 秒後にテスト通知が届くことを確認します。iPhone の通知には iOS 16.4 以降が必要です。
通常返信、定時タスク、自律チェック・外部通知、承認待ち、バックグラウンド作業の完了・失敗、エラーが通知され、PWA の「通知」設定から種別ごとのミュートや表示設定を切り替えられます。通知をタップするとチャットが開きます。

通知の署名鍵と端末の購読情報は `DB_PATH`（既定は `data/my_agents.db`）に保存されます。
接続先のホスト名・ポートや DB を切り替える場合は、旧環境で「通知をオフ」にしてから新環境で再登録します。

<details>
<summary>代替手段：Cloudflare Tunnel + Cloudflare Access</summary>

トンネルから通常のエージェントを操作できるため、起動前に Cloudflare Access で本人だけにアクセスを制限します。

1. Cloudflare Access で対象ドメイン（例：`agents.example.com`）全体を保護し、本人のメールアドレスだけを許可します。
2. Cloudflare Zero Trust の **Networking → Tunnels** で `cloudflared` トンネルを作成し、対象ドメインを `http://127.0.0.1:8000` に転送します。
3. 通常の LLM 設定に加え、`.env` に次の 2 行を設定します（`HOST` は既定の `127.0.0.1` のまま）。

```dotenv
PUBLIC_HOST=agents.example.com
PUSH_SUBJECT=https://agents.example.com
```

4. アプリと `cloudflared` を起動し、スマホで `https://agents.example.com/pwa/` を開いて Cloudflare Access で認証します。以降は上の「PWA のインストールと通知」と同じです。

</details>
