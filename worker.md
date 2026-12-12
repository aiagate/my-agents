# worker.md — 子エージェント作業メモ

- 何かを書く前にリポジトリルートの `AGENTS.md` を読み、仕様はコードを正本として確認する（docs は参照しない）。
- 検証はリポジトリルートから、通常は関連箇所のみ:
  `UV_CACHE_DIR=.uv-cache uv run ruff check <関連パス>` &&
  `UV_CACHE_DIR=.uv-cache uv run ruff format --check <関連パス>` &&
  `UV_CACHE_DIR=.uv-cache uv run ty check <関連パス>` &&
  `UV_CACHE_DIR=.uv-cache uv run pytest -v <関連テスト>`
  統合前はパス指定を外して全件を実行する。実 VM 検証は任意。
- `.env` の値を読み取り・出力しないこと。指示がない限り `git commit` / `git push` を実行しないこと。
- 説明 Docstring は書かない。契約は型・命名・テストで表す。`#` コメントはコードから読み取れない Why のみ。
- 元に戻せる判断は自分で行い、選択と理由を報告する。止まるのはデータ削除・共有ブランチへの force-push・実行の外への連絡のときだけ。
- 報告: 変更内容、検証方法（正確なコマンドと出力）、カバーしなかった範囲。
