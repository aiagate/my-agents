# my-agents

## 起動方法

Python 3.13 以上、uv、Node.js、npm を用意し、`.env` に `LLM_BASE_URL`、`LLM_API_KEY`、`LLM_MODEL` を設定します。
サンドボックスは既定で Docker + gVisor を使います。Apple Container を使う場合は `SANDBOX_MODE=apple_container` を設定します。

初回と PWA の更新時に、リポジトリのルートでビルドします。

```sh
npm --prefix pwa ci
npm --prefix pwa run build
```

次のコマンドで起動し、[my-agents](http://127.0.0.1:8000/pwa/) を開きます。

```sh
uv run --env-file .env python -m my_agents.main
```

## スマホでの通知確認（Cloudflare Tunnel）

### トンネルの確認と作成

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

### 起動

設定済みの開発用 Mac では、通常起動の代わりに次の 2 コマンドを別々のターミナルで順に実行します。
専用の検証環境で、登録済みの通知購読を引き継ぎます。

```sh
uv run uvicorn app:app --app-dir "$HOME/.my-agents/push-dev" --host 127.0.0.1 --port 8000 --timeout-graceful-shutdown 3
```

```sh
uv run python "$HOME/.my-agents/push-dev/tunnel.py"
```

スマホで [検証用 PWA](https://agents-dev.shimae.dev/pwa/) を開き、Cloudflare Access で認証します。
初回はホーム画面に追加し、アイコンから起動して「通知」→「通知を許可」→「テスト送信」を選びます。
