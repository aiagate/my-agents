---
name: apple-container-verify
description: >-
  Use this skill when verifying my-agents sandboxes with Apple Container microVMs
  on macOS instead of Docker/gVisor. Covers daemon readiness, cached image checks,
  static analysis with UV_CACHE_DIR, optional live microVM tests, and leftover
  container leak checks.
description-ja: >-
  macOS 環境で Docker/gVisor の代わりに Apple Container（container CLI / マイクロVM）を使って
  my-agents の隔離検証・リーク確認を行う際に使用する。
---

# Apple Container Verify

macOS ホスト上の Apple Container ランタイム（`container` CLI）を用いて、実マイクロVM隔離とテストスイートを安全・再現可能に検証する手順。実マイクロVM検証は任意で、通常は静的解析とテストで足りる。

## 前提チェック

1. `container` CLI と起動状態を確認する:
   ```sh
   which container && container system status
   ```
2. ローカルキャッシュ済みイメージを確認する（`Settings.docker_image` の既定値は `python:3.13-slim` だが、`tests/execution/sandbox/test_container.py` 等でキャッシュ済み `python:3.12-slim` を使う場合がある）:
   ```sh
   container image ls
   ```

## 検証手順

1. 静的解析・フォーマット・型チェック（`~/.cache/uv` 権限エラーを避けるため `UV_CACHE_DIR=.uv-cache` を前置）:
   ```sh
   UV_CACHE_DIR=.uv-cache uv run ruff check .
   UV_CACHE_DIR=.uv-cache uv run ruff format --check .
   UV_CACHE_DIR=.uv-cache uv run ty check
   ```
2. 実マイクロVMライブ検証（任意。実行する場合は 0 skipped を確認。現行 tests にライブテストが無ければこの手順は省略する）:
   ```sh
   UV_CACHE_DIR=.uv-cache uv run pytest tests/execution/sandbox/test_container.py -v
   ```
3. テスト実行（統合前などは全件を直列で実行する）:
   ```sh
   UV_CACHE_DIR=.uv-cache uv run pytest -v
   ```
4. 残存コンテナ確認（終了コード 0 を確認し、テスト用 `my-agents-*` が 0 件であること）:
   ```sh
   container ls -a
   ```

## ガードレール

- `.env` の中身（`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` 等）を出力・表示しない。設定テスト以外で `.env` 読込を避けたい場合は `PYTHON_DOTENV_DISABLED=1` を使用する。
- ローカルで実アプリを `SANDBOX_MODE=apple_container` 起動する際、`python:3.13-slim` が未取得なら `DOCKER_IMAGE=python:3.12-slim`（キャッシュ済みタグ）を指定するか事前にイメージを pull する。
- 既存の Docker/gVisor デフォルト設定（`SANDBOX_MODE=gvisor`）は変更しない。
