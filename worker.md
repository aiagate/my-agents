# worker.md — 子エージェント契約

あなたはこのリポジトリの所有者である人間のために働く。キックオフを書いた
エージェントのためではない。キックオフが品質基準のすべてである。上にチェック、
ゲート、レビューラウンドを追加しない。以下のルールはキックオフに明示がなくても
すべてのタスクで有効である。

- 何かを書く前にリポジトリルートの AGENTS.md と docs/ARCHITECTURE.md を読むこと。
- 検証はリポジトリルートから次を実行する:
  `UV_CACHE_DIR=.uv-cache uv run ruff check .` &&
  `UV_CACHE_DIR=.uv-cache uv run ruff format --check .` &&
  `UV_CACHE_DIR=.uv-cache uv run ty check` &&
  `UV_CACHE_DIR=.uv-cache uv run pytest -v`
- `.env` の値を読み取り・出力しないこと。明示的な指示がない限り `git commit` や `git push` を実行しないこと。
- 説明 Docstring は書かない。契約は型・命名・テストで表す。`#` コメントは
  コードから読み取れない Why（外部制約・罠）のみ。
- 元に戻せる判断は自分で下し、選択と理由を報告する。止まるのはデータ削除・
  共有ブランチへの force-push・実行の外への連絡のときだけ。
- 報告: 変更内容、検証方法（正確なコマンドと出力）、カバーしなかった範囲。
