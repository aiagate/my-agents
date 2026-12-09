# AGENTS.md — my-agents 開発ガイドライン

## プロジェクトの目的と設計思想
`my-agents` は、単一セッション（スレッド分割なし）で動作する個人向け自律AIエージェントである。
最優先の設計思想は **「ユーザーへの価値提供に直接関わるコードの密度を最大化する」** こと。
自前インフラ、過剰な抽象化、ボイラープレートを排除し、記憶管理は Obsidian + Git、実行隔離は Docker + gVisor へ委譲する。

詳細は `docs/ARCHITECTURE.md` を参照すること。

## 技術スタックと規約
- **言語・ランタイム:** Python 3.13+
- **パッケージ管理:** `uv` のみを使用（`pip` は使用禁止）
- **静的解析・フォーマット:** `ruff`（行長88文字）、`pyright`
- **テスト:** `pytest`（`anyio`, `pytest-mock`）
- **Web / 非同期:** `FastAPI`, `uvicorn`, `asyncio`
- **ディレクトリ構成:** Package-by-Component（機能単位のモジュール分割）
- **エラーハンドリング:** 制御フローに例外を使わず、Result型パターン（成功/失敗の明示的返却）を基本とする。
- **キャッシュ回避:** サンドボックス等で `uv` が `~/.cache/uv` 権限エラーになる場合は `UV_CACHE_DIR=.uv-cache` を前置して実行する。
- **シークレット保護:** `.env`（`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` 等）の値を読み取り・出力しない。

## 実装上の厳格なルール（禁止事項）
1. **ツールを増やさない:**
   - エージェントに公開する基本ツールは `execute_bash(command: str, timeout_sec: int)` のみとする。
   - 個別のファイル読み書きツールや検索ツールは実装しない（すべて Bash 経由で行う）。
   - `timeout_sec` は呼び出しごとにモデル自身が正の整数で指定する。Bash 実行にハーネス側の固定上限を設けず、コマンドが終了するか指定時間に達するまで同じ呼び出しで待機する。
2. **フロンティアモデルに厚いハーネスを被せない:**
   - メイン対話（Foreground）のシステムプロンプトは「環境仕様のみ（約200語）」に留める。行動ルールやワークフローを長文で書かない。
   - 固定閾値での自動要約（Auto-compaction）は実装しない。代わりに、毎ターンのリソースメーター付与と、モデル自身による履歴ファイル編集（剪定）を提供する。
3. **記憶DBをリポジトリ内に作らない:**
   - 記憶の正本は外部の Obsidian Vault（Markdown + YAML Front Matter + Git）とする。
   - 初期フェーズでベクトルDBや複雑な検索基盤を構築しない（`MEMORY.md` の常時注入 + `ripgrep` 検索で完結させる）。
4. **権限境界をコードで強制する:**
   - 通常セッション・バックグラウンドワーカーが書き込めるのは Vault 内の `00_inbox/`（新規追記のみ）と `01_handoffs/` のみ。
   - `10_memory/` の更新は日次集約バッチ（Consolidation）のみに限定する。
5. **過剰なミドルウェアを導入しない:**
   - Phase 1〜3 は Python 単一プロセス（`asyncio.Queue` + SQLite永続化）で完結させる。Redis やメッセージブローカーは導入しない。

## 開発の進め方
- `docs/ARCHITECTURE.md` の **Phase 1** から順に実装する。
- 各フェーズの完了条件（Definition of Done）を満たし、テストが通る状態を作ってから次へ進むこと。
- **macOS 検証時の実行ランタイム:** デフォルトの `SANDBOX_MODE=gvisor`（Docker+gVisor）は維持しつつ、Docker 未導入の macOS 環境では `SANDBOX_MODE=apple_container`（`container` CLI）で実マイクロVM検証を行う（既定イメージ `python:3.13-slim` が未取得の場合はキャッシュ済み `DOCKER_IMAGE` を指定する）。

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
