---
name: let-me-run
description: Start or restart my-agents, or prepare it for local verification. Use when the user wants to run, launch, or manually test the current changes in their local environment.
description-ja: my-agents の起動・再起動と手元での動作確認を行う。
---

# Let Me Run

ユーザー自身が手元の環境で実行し、動作を確認できる状態にする。

## Context

- ユーザーはプロジェクトのリポジトリルートにいるものとする。
- 提示するコマンドは、リポジトリルートからの実行を前提とする。

## 起動・再起動の手順

1. 対象の worktree と起動中のプロセスを確認する。初回と PWA 更新時は `npm --prefix pwa ci`、`npm --prefix pwa run build` を順に実行する。
2. Tailscale 利用時は `tailscale serve status` で対象ポートへの既存の転送を確認し、HTTPS URL のホスト名を `PUBLIC_HOST` に使う。macOS で CLI が PATH にない場合は `/Applications/Tailscale.app/Contents/MacOS/Tailscale` を使う。
3. 既定の Docker + gVisor を使えない Mac では Apple Container の起動状態とイメージを確認する。停止中なら `container system start` を実行する。`container image ls` で取得済みのタグを確認し、`SANDBOX_MODE=apple_container` と必要に応じて `DOCKER_IMAGE` を指定する。
4. 起動コマンドは `uv run --env-file .env python -m my_agents.main`。前回コマンドで一時指定した設定は、新しいシェルには残らない。再起動時も同じ指定を付ける。例は次のとおり。

```sh
PUBLIC_HOST=my-mac.example.ts.net SANDBOX_MODE=apple_container DOCKER_IMAGE=python:3.12-slim uv run --env-file .env python -m my_agents.main
```

5. 切り替え前に同じ環境変数と `uv run --env-file .env python` で以下を実行する。設定値は表示せず、実際の履歴や Vault を使わずに Bash を確認する。LLM への送信は行わない。

```python
import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

from my_agents.agents.llm import chat_model
from my_agents.config import load_settings
from my_agents.execution.sandbox.bash import create_bash_sandbox

settings = load_settings()
assert chat_model(settings) is not None, "LLM is not configured"
with TemporaryDirectory() as tmp:
    vault = Path(tmp) / "vault"
    vault.mkdir()
    isolated = settings.model_copy(update={"workspace_path": Path(tmp) / "workspace", "obsidian_vault_path": vault})
    sandbox = create_bash_sandbox(isolated)
    result = asyncio.run(sandbox.execute("printf sandbox-ok", timeout_sec=30))
    assert result.exit_code == 0 and result.stdout == "sandbox-ok"
    print(type(sandbox).__name__, "sandbox-ok")
```

6. 対象の旧プロセスを停止して起動し、実際の接続先で `/health` と `/pwa/` を確認する。LLM 設定の確認と実モデルの応答確認を区別して報告する。

## Instructions

- 現在の実装状況と実行に必要な前提条件を確認する。
- 依存関係の不足やビルドエラーなど、実行を妨げる問題は必要最小限の範囲で解消し、必要なセットアップやビルドを済ませる。
- 既存の実行環境や設定を不必要に変更しない。
- スマホ・別端末からの利用には Cloudflare Tunnel より Tailscale Serve を推奨する。既存の Serve 設定と競合しない HTTPS ポートを選び、`HOST` はループバックのまま、`PUBLIC_HOST` にはホスト名のみを指定する。アプリと Serve の起動手順、スマホ用の HTTPS URL（`/pwa/`）、ホーム画面への追加方法を案内する。
- 環境変数や認証情報など、ユーザー操作が必要な前提条件は推測で埋めない。
- 動作確認専用のプロセスは終了時に停止する。ユーザーが起動を依頼したアプリは稼働させておく。
- 提示するコマンドにはパイプ（`|`）、連結演算子（`&&`、`;`）、バックグラウンド実行（`&`）を使わず、1コマンド1行にする。
- AI側でテストや起動確認を行った場合でも、ユーザー向けの実行コマンドや確認手順の提示を省略しない。

## Output

以下の要素を簡潔に提示する（該当しない項目は省略する）。

- AI側で実施した準備や修正の概要
- ユーザー側で事前に必要な対応（環境変数・認証情報・外部ツールなど）
- 実行コマンド（複数プロセス同時起動時は役割と起動順を明記し、ターミナル単位で分離）
- アクセス先URL（Webアプリケーションの場合）
- 動作確認の操作手順と、それぞれの期待される結果

## Completion Criteria

ユーザーが追加の調査や準備を必要とせず、提示されたコマンドを実行するだけで直ちに動作確認を開始できること。
