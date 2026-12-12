# AGENTS.md — my-agents 開発ガイドライン

## プロジェクトの目的
`my-agents` は、単一セッション（スレッド分割なし）で動作する個人向け自律AIエージェント。
開発初期は機能の実装スピードを優先し、シンプルさを保つ。過剰な抽象化や自前インフラは作らない。

## 技術スタックと規約
- **言語・ランタイム:** Python 3.13+
- **パッケージ管理:** `uv` のみを使用（`pip` は使用禁止）
- **テスト:** `pytest`
- **Web / 非同期:** `FastAPI`, `uvicorn`, `asyncio`
- **エラーハンドリング:** 通常の Python 例外を使う。
- **キャッシュ回避:** `uv` が `~/.cache/uv` 権限エラーになる場合は `UV_CACHE_DIR=.uv-cache` を前置して実行する。
- **シークレット保護:** `.env`（`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` 等）の値を読み取り・出力しない。

# Ponytail, lazy senior dev mode

