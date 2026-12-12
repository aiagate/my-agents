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

## スマホでチャットと通知を使う（Cloudflare Tunnel）

PC とスマホで同じチャット履歴、Vault、バックグラウンド作業を共有します。
トンネルから通常のエージェントを操作できるため、起動前に Cloudflare Access で本人だけにアクセスを制限します。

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
初回はホーム画面に追加し、アイコンから起動して「通知」→「通知を許可」→「テスト送信」を選びます。
承認待ちとバックグラウンド作業の完了・失敗が通知されます。通知をタップするとチャットが開きます。

通知の署名鍵と端末の購読情報は `DB_PATH`（既定は `data/my_agents.db`）に保存されます。
以前の通知検証用 DB とは別なので、DB を切り替える場合は旧環境で「通知をオフ」にしてから新環境で再登録します。
