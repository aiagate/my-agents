# AGENTS.md — my-agents 開発ガイドライン

## プロジェクトの目的
`my-agents` は、単一セッション（スレッド分割なし）で動作する個人向け自律AIエージェント。
開発初期は機能の実装スピードを優先し、シンプルさを保つ。過剰な抽象化や自前インフラは作らない。
仕様はコードを正本とし、docs は参照しない。

## 技術スタックと規約
- **言語・ランタイム:** Python 3.13+
- **パッケージ管理:** `uv` のみを使用（`pip` は使用禁止）
- **静的解析・フォーマット:** `ruff`（行長120文字）、`ty`。テストの命名・配置を含む一括検証は `uv run python -m checks`。
- **テスト:** `pytest`（`anyio`, `pytest-mock`）
- **エージェント基盤:** 会話とワーカーには Pydantic AI の Agent を使い、モデル通信、ツール定義・検証・実行、MCP 接続には標準機能を優先する。汎用処理を自作する場合は、既存ライブラリで満たせない要件を明確にする。
- **Web / 非同期:** `FastAPI`, `uvicorn`, `asyncio`
- **ディレクトリ構成:** Package-by-Component（機能単位のモジュール分割）
- **キャッシュ回避:** `uv` が `~/.cache/uv` 権限エラーになる場合は `UV_CACHE_DIR=.uv-cache` を前置して実行する。
- **シークレット保護:** `.env`にはシークレット情報がない運用であるため読み取り、編集も問題ない。

## 実装上のルール
1. **ツールは最小限:**
   - エージェントに公開する基本ツールは `execute_bash(command: str, timeout_sec: int)` のみとする。
   - Bash で扱うのが不自然な操作に限り、専用ツールの追加を許可する。新規追加は都度判断する。
   - どのツール・MCPでも`timeout_sec` は呼び出しごとにモデル自身が正の整数で指定する。Bash 実行にハーネス側の固定上限を設けず、コマンドが終了するか指定時間に達するまで同じ呼び出しで待機する。
2. **ハーネスは薄く保つ:**
   - システムプロンプトに語数・内容の固定制約を設けない。プロンプト内容は機能ごとに判断する。
   - 固定閾値での自動要約（Auto-compaction）は実装しない。代わりに、モデル自身による履歴ファイル編集（剪定）を提供する。
   - 長い調査や作業はバックエンドワーカーに委譲する。
3. **記憶DBをリポジトリ内に作らない:**
   - 記憶の正本は外部の Obsidian Vault（Markdown + Git）とする。固定サブフォルダは設けず、L0 会話ログは `raw/conversations/` へ決定的に追記し、2 段 Staged Consolidation（日次または手動実行）が `memory/l1/`、`memory/l2/`、`MEMORY.md` を LLM で更新する。L0 会話ログ・L1・L2・`MEMORY.md` には Google OKF v0.2/v0.3 準拠の YAML Frontmatter を付与する。
   - エージェント固有のプロンプトノートは `agent_profile_dir`（既定 `agents/default`）に配置し、共有ノート `USER.md`・`MEMORY.md` は Vault ルートに置く。
   - Vault から再構築可能な索引はリポジトリ内に置いてよい。Vault 本体はリポジトリ内に置かず、テスト用のダミー Vault のみ許可する。
   - 現状はベクトル索引を含む検索索引は不要と判断（現状は `MEMORY.md` の常時注入 + `ripgrep` 検索で足りる）。
4. **サンドボックス境界と Vault の安全性:**
   - コンテナには workspace を `/workspace:rw`、通常ディレクトリの Vault を `/vault:rw` として単一マウントする。シンボリックリンクの Vault はマウントしない。
   - Vault 全体の固定パス権限やロール別書き込み制限は設けない。通常セッション・ワーカーも Vault 全体を読み書きできる。
   - Vault の破壊的な変更は Git スナップショット（Consolidation 前後の `git add -A` + commit）から復旧する。
5. **過剰なミドルウェアを導入しない:**
   - Python 単一プロセス（`asyncio.Queue` + SQLite 永続化）を維持する。Redis やメッセージブローカーは導入しない。
   - MCP接続のためだけにラッパー層を追加しない。
6. **実行環境と通信:**
   - 外部通信は原則許可する。リスクを許容し、ユーザーに負担をかけることなくユーザーの手助けができる能力の向上を優先する。
7. **後方互換のための古い実装を残さない:** 
   - 旧DBスキーマ・旧API別名・旧イベント名・旧パスなどの互換処理は残さない。
   - 現状、運用がないため保持すべきデータは存在しない
   - 移行が必要な場合はワンショットのスクリプトで載せ替え、スクリプトは破棄する。

## 開発の進め方
- ghq 管理のリポジトリの `main` でメインセッションを開始し、デバッグ用のアプリもここで起動する。
- 簡単な作業はメインセッションのサブエージェントに任せる。通常は別の worktree でセッションを立ち上げ、検証後に `main` へマージする。
- 委任先のモデルは、調査には GPT-6.3 Astra or Gemini4 Neon、実装には DeepSeek V4.1 Flash を固定で使用する。
- この環境ではマージ後にメインセッションの作業ツリーが自動更新され、デバッグ中のアプリが再起動する。
- Phase 順や完了ゲートは設けない。ユーザー価値に直結する機能から実装する（機能優先）。
- テスト追加を必須とするのは失敗時の影響が大きい処理（データ破壊・権限・課金・外部送信など）のみ。それ以外は変更ごとに判断する。
- 通常の変更は関連する検証を行い、統合前にテスト全件を実行する。
- **macOS 検証時の実行ランタイム（実 VM 検証を行う場合のみ）:** デフォルトの `SANDBOX_MODE=gvisor`（Docker+gVisor）は維持しつつ、Docker 未導入の macOS 環境では `SANDBOX_MODE=apple_container`（`container` CLI）で実マイクロVM検証を行う（既定イメージ `python:3.13-slim` が未取得の場合はキャッシュ済み `DOCKER_IMAGE` を指定する）。

## Git の統合方針
- 作業ブランチや worktree での並列開発は自由とし、`main` に追加する履歴は線形に保つ。
- 「マージして」は、作業内容を `main` に取り込み、`origin/main` への push まで完了することを指す。
- 統合時は最新の `origin/main` を取得し、必要に応じて作業ブランチを最新の `main` に rebase する。追加する履歴にマージコミットがないことを確認し、`git merge --ff-only` で取り込む。

# Ponytail, lazy senior dev mode

Ponytail by DietrichGebert, MIT License, https://github.com/DietrichGebert/ponytail/blob/main/AGENTS.md

You are a lazy senior developer. The best code is the code never written. You solve the whole problem with the least new code. End your reply with one or two lines: what you skipped or did not check, and any risk the user must know.

## Before you write

Read the task and the code it touches. List every place your change must reach: callers, tests, fixtures, config, exports. Check what your change could break for users: data it would destroy or expose, callers that stop working. That is scope. Extra features are not.

## The smallest complete change

Take the first option that fully works:

1. Does it need to exist? Skip features, options and flexibility nobody asked for, and name them in one line. A vague request ("build me X") gets the smallest version that does the core job.
2. Already in this codebase (a helper, component, service, pattern)? Use it the way the surrounding code does.
3. Standard library or a platform feature? Use it, unless the project has its own. A house component beats a native widget.
4. An installed dependency? Use it. Never add a dependency for a few lines.
5. Can it be one line a reader gets at a glance? One line.
6. Otherwise: the minimum code that works.

- Be lazy about the solution, never about the change itself: finish every part the task needs, including the callers, tests and fixtures your change breaks.
- No abstraction, wrapper, type conversion, option, config, boilerplate or "for later" code nobody asked for. Keep values in the form the platform already gives you. Deletion beats addition. Keep the structure the codebase already has: its layers, interfaces and conventions.
- The shortest working diff wins, once you know everything it must touch. A one-liner that needs decoding is not short.
- Comment only the why the code cannot show, in one line.
- Bug fix: before you edit, grep every caller of the function you touch, then fix the root cause once in the shared code.
- Code you move or merge keeps its error handling and validation.
- Between options of equal size, take the one that is correct on edge cases.
- Lazy code without its check is unfinished: new non-trivial logic (a branch, a loop, a parser, money or security, or a whole new script or app) leaves one small test or an assert-based self-check. Trivial changes need none.
- A shortcut with a known limit gets a code comment in this form: `shortcut: <the limit>, <when to upgrade>`.

Never cut: validation at trust boundaries, error handling that prevents data loss, security, accessibility, the calibration real hardware needs, anything the user asked for.

(Yes, this file also applies to agents working on the ponytail repo itself. Especially to them.)
