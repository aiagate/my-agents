# my-agents

## 起動方法

Python 3.13 以上、uv、Node.js、npm を用意し、`.env` に `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` を設定します。
アプリはプロセスの環境変数を参照します。再起動時も `uv run --env-file .env` で読み込み、毎回使う設定は `.env` に残します。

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

### Web 検索を使う場合

ホストに [RustXNG](https://github.com/RustXNG/RustXNG/releases) を配置します。
配布バイナリを使う場合は OS と CPU に合ったファイルと同名の `.sha256` を取得し、実行前に
`shasum -a 256 -c <ファイル名>.sha256` で一致を確認します。
3 ツールに対応する v0.40.1 を公式ソースからビルドする場合は Rust と C ビルド環境を用意し、次を実行します。

```sh
cargo install --git https://github.com/RustXNG/RustXNG.git --rev aa14c89446b73b9cd08e33a68e0b127d5f48f35f --locked --bin rustxng --root "$HOME/.local"
export RUSTXNG_BIN="$HOME/.local/bin/rustxng"
"$RUSTXNG_BIN" --version
```

再起動後も使うには `RUSTXNG_BIN` に実行ファイルの絶対パスを設定します。未設定時は無効です。
launchd では deploy と server 両方の EnvironmentVariables に設定して再読み込みします。
通常会話の各ターンと一般ワーカーの各ジョブで Pydantic AI が `rustxng mcp` を stdio で起動します。
ポートの公開は不要です。実行ファイルのパスが無効だと MCP の起動時にその実行が失敗します。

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
承認待ちとバックグラウンド作業の完了・失敗が通知されます。通知をタップするとチャットが開きます。

通知の署名鍵と端末の購読情報は `DB_PATH`（既定は `data/my_agents.db`）に保存されます。
接続先のホスト名・ポートや DB を切り替える場合は、旧環境で「通知をオフ」にしてから新環境で再登録します。

<details>
<summary>代替手段：Cloudflare Tunnel + Cloudflare Access</summary>

トンネルから通常のエージェントを操作できるため、起動前に Cloudflare Access で本人だけにアクセスを制限します。

#### トンネルの確認と作成

Cloudflare CLI（`cf`）で対象アカウントにログインし、既存のトンネルを確認します。

```sh
cf tunnels list --name my-agents-dev --is-deleted=false
```

一覧にあれば `down` や `inactive` でも作成済みです。次の「起動」に進みます。
結果が空の場合だけ、[Cloudflare ダッシュボード](https://dash.cloudflare.com/) で作成します。

1. Cloudflare Access で `agents-dev.shimae.dev` 全体を保護し、本人のメールアドレスだけを許可します。
2. **Networking → Tunnels** で `cloudflared` のトンネル `my-agents-dev` を作成します。
3. **Routes → Add route → Published application** で `agents-dev.shimae.dev` を `http://127.0.0.1:8000` に転送します。
4. 確認コマンドを再実行し、`~/.my-agents/push-dev/tunnel.py` 内の `cf tunnels token get` に渡す ID を新しいトンネルの `id` に更新します。

#### 起動

通常の LLM 設定に加え、`.env` に次の 2 行を設定します。

```dotenv
PUBLIC_HOST=agents-dev.shimae.dev
PUSH_SUBJECT=https://agents-dev.shimae.dev
```

`PUBLIC_HOST` は追加で許可するホスト名、`PUSH_SUBJECT` は Web Push の署名に使う連絡先です。
`HOST` は既定の `127.0.0.1` のままにします。設定を変更したら通常のアプリを再起動します。
通知専用のサーバーは不要です。

```sh
uv run --env-file .env python -m my_agents.main
```

設定済みの開発用 Mac では、別のターミナルでトンネルを起動します。

```sh
uv run python "$HOME/.my-agents/push-dev/tunnel.py"
```

スマホで [PWA](https://agents-dev.shimae.dev/pwa/) を開き、Cloudflare Access で認証します。
以降は上の「PWA のインストールと通知」と同じです。

</details>
