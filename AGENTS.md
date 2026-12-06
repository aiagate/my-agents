# プロジェクトの概要

本プロジェクトはLive2Dや3DCGとSTT、TTSによる音声会話インタフェースを用いたキャラクターAIインタフェースの構築を目標としています。

## 成り立ち

既存のAIハーネスではブラックボックス化してしまう「コンテキスト管理」「記憶層の実装」に注力し、強みとするために自作している。
既存のハーネスやプロダクトにある機能はAI駆動開発の普及によって進化が早く、自作したりする意味が薄いと判断。
大多数の機能はライブラリや既存の仕組みに乗っかる方向で交換可能に設計する。それにより今後も保守作業が必要になってしまう領域を狭くすることができ、コードの価値提供濃度を高めるのが主題です。
今後を考えて一発で終わる作業や後々楽になる作業はサボらないで全力投球が良いと考えています。
例えばDBの構造が変わる場合のマイグレーションは不要です。なぜなら未完成のプロジェクトであり、完成するまで載せ替えるべき本番データなどもない。マイグレーションのコードは価値を生まないからです。
例えばメッセージのソートのためにIDを`mー1`、`m-192`などと振って、IDから数値部分を抜き出して数値型に変換してソートするような実装は不要です。なぜならソートのプログラムは作る価値がないからです。
# プロジェクト概要 (Project Overview)

## 1. ゴール
Live2D / 3DCG アバターと、STT（音声認識）・TTS（音声合成）による音声会話を用いた「キャラクターAIインタフェース」を構築する。

## 2. 設計思想と注力領域
本プロジェクトの最大の目的は、**コードの価値提供濃度を高め、将来の保守コストを最小化すること**にある。

### コア領域（自作・注力する部分）
* **コンテキスト管理**
* **記憶層の実装**

既存のAIハーネスではブラックボックス化しやすい上記2点に開発リソースを集中し、本プロジェクトの強みとする。

### 非コア領域（ライブラリ・既存基盤に任せる部分）
* LLM呼び出し、STT、TTS、Live2D / 3DCG 描画、汎用的な周辺機能など。
* AI駆動開発の普及により周辺エコシステムの進化は極めて速いため、これらを自作する意味は薄い。
* **方針:** 既存のライブラリや仕組みを積極的に採用し、**いつでも交換可能な構成**にする。コア領域（コンテキスト・記憶層）と非コア領域の間には薄いインターフェースを設け、具体的な実装詳細をコア層から隠蔽する。

---

## 3. 開発原則（AIエージェント向けルール）

### 積極的に投資すべきこと（妥協しない領域）
後からやり直すコストが高い作業や、将来の変更を楽にする基盤づくりには全力で取り組む。
* **境界とインターフェースの設計:** コアと非コアの依存方向を明確に保つ。
* **型安全性と構造の整理:** 厳密な型定義、責務の明確なモジュール分割。
* **シンプルさの維持:** 将来の拡張を想定した過剰な抽象化は避け、現在の要件に対して最も見通しの良い構造を選ぶ。
* **よりAI駆動開発に向いた言語やフレームワーク、ライブラリへの載せ替え:** 現状の資産に囚われることなく、より良い開発スピードのために抜本的な転換のためのコストを払うことを厭わない。

### やってはいけないこと（価値を生まないコードの排除）
現在は未完成の開発フェーズであり、**後方互換性の維持よりも設計のシンプルさを優先する（破壊的変更を許容する）。**

* **DBマイグレーションを書かない**
  * *Don't:* スキーマ変更に伴うマイグレーションスクリプトや、旧データからの移行処理の実装。
  * *Do:* 本番データは存在しないため、スキーマ変更時はDBを破棄・再作成する前提で設計する。
* **車輪の再発明（独自パース・独自ソート等）をしない**
  * *Don't:* 例えば`m-1`、`m-192` のような独自フォーマットのIDを採番し、アプリ側で数値変換してソートするような処理。
  * *Do:* 採番や並び替えはDBや言語の標準機能（AUTO INCREMENT、タイムスタンプ、UUIDv7、ULID等）に任せ、自前でロジックを書かない。
* **不要なフォールバック・互換コードを残さない**
  * *Don't:* リファクタリング時に古い仕様や旧フィールドをサポートし続けるコード。
  * *Do:* 古い実装は綺麗に削除し、最新の設計だけを残す。

---

## 4. 現在の開発スコープ（必要に応じてユーザー側で更新）
* **現在のフェーズ:** [テキスト入出力での記憶層・コンテキスト管理の検証・AIからの発話（Events, HEATBEAT等）]
* **対象外:** [Live2D、3Dモデル連携および音声入出力]

# 規約と強制手段

制約の本体は backend/tools/project_lint/rules/ と
backend/pyproject.toml（Ruff / ty）と .githooks/ にある。レイヤーは `core/`（純粋関数・
不変モデル・副作用ゼロ）と `shell/`（SQLite・pydantic-ai・Starlette）の 2 層で、
依存は `shell/` → `core/` の一方向だけである。この表は規約と強制手段の対応を示す
索引であり、強制手段の空欄を見つけるための道具である。

新規 PL ルールの入場条件:

- 「2 回起きた実ミス」の失敗クラスからだけ作る。抽象的な懸念による先回りルールを作らない。
- 導入時に実際の違反コード断片に対して新チェックが fail することを
  backend/tests/test_project_lint_rules.py で証明する（`test_plXXX_regression_<class>`
  と名付け、`#` コメントに起票元（日付・スレッド・関連 SHA）を残す）。
- 解決は Architecture > Types/Lint > Test > Docs の順で上位層から試みる。
- 例外を許す場合は理由と人間承認を要し、対象の直上に `# reason=...` を残す。
  許可リストは該当ルール実装内でのみ管理する。インライン抑止は PL008 が禁止済み。

| 規約 | 強制手段 |
| --- | --- |
| 秘密を平文 str で持ち歩かない | PL001 + backend/src/my_agents/core/types.py（SecretStr 再輸出） |
| テストのエラー検証は kind とメッセージを両方見る | PL002 + backend/tests/helpers.py（assert_err） |
| 列挙分岐の網羅を型で強制する | PL003 + ty（assert_never） |
| 依存は shell→core の一方向。core は shell と外部 I/O を import しない | PL004 |
| ty の既定診断を有効にし、警告でも失敗させる | PL005 + backend/pyproject.toml（ty 設定） |
| 説明 Docstring を書かない。仕様は型・命名・テストで表す | PL006（hint が修正行動を指示） |
| カバレッジ 100%（分岐込み）を維持 | backend/pyproject.toml（fail_under=100 / branch）+ PL007 |
| インライン抑止（noqa / type: ignore）を使わない | PL008 + Ruff PGH003/PGH004/RUF100 |
| cast による型のすり替えをしない | backend/pyproject.toml（Ruff TID251） |
| テストは実挙動を検証し内部実装を写さない | PL010 |
| dataclass の生成 __init__ 引数にプライベートフィールドを露出させない | PL011 |
| エントリポイントと __init__ は thin に保つ | PL014 |
| os.environ をグローバルに読み書きしない（注入で渡し、読み取り許可は起動入口 backend/src/my_agents/shell/server.py のみ） | PL015 |
| frozen dataclass に実行時可変コレクションを置かない（Sequence/Mapping は可） | PL016 |
| テストは他レイヤーの内部を monkeypatch しない | PL018 |
| Result のエラー型は例外でなく AppError（kind + message） | PL019 + flow-res 型 |
| logging/print を直接使わず IAppLogger を通す（許可は backend/src/my_agents/shell/logger.py のみ） | PL020 + Ruff T201 |
| LLM 向けツール定義に Field description を付ける | PL022 |
| 公開 API の型注釈に非公開型を露出しない | PL023 |
| 設定例外は直上の `# reason=` で統治し、per-file-ignores を使わない | PL024 |
| 回帰テスト・文書・フック・公開 API の整合を保つ | PL025 |
| Python 3.14+ 前提・__future__ annotations と typing.Any を使わない | backend/pyproject.toml（requires-python / Ruff TID251）+ ty python-version |
| コミット前に Ruff / ty / project_lint を通過させる | .githooks/pre-commit + CI |
| コミットメッセージは Conventional Commits 形式（英語） | .githooks/commit-msg（type・形式・ASCII。字数・命令形は判断） |


# 判断のみの規約

- コミットメッセージの件名は英語・命令形。補足は本文（body）に理由や要点を短い英文で書く。
- `#` コメントは外部制約や罠など、コードと型から読み取れない Why に限る
  （Ruff ERA001 はコメントアウトコードのみ検出。What コメントの排除は判断）。
- ジェネリクスの型引数は定義の TypeVar と変性（入出力の向き）を確認して決める。
- 件数・文字数・実行回数などに独自の上限を設けるときは、何を守るための上限か、超えたときに何が起きるかを説明できるようにする。制限を撤廃する際は、同じ目的の別の制限へ機械的に置き換えない。表示や一度の取得量を絞る場合は、保存する原文を保ち、必要な続きに到達できるようにする。
- メインセッションは子エージェントのオーケストレーションに専念し、実装・調査・テスト実行はサブエージェント（dsh + DeepSeek V4.1 Flash）で回す。
- 子エージェント／別スレッドのキックオフ 1 行目は「Read the worker.md at the repository root before anything else.」で始める（AGENTS.md の子への自動注入は前提としない、上流 Issue #28704）。修正ラウンド・再試行・次タスクでは既存の子を延命せず、目的・直前の報告・ブランチを渡してフレッシュ起動する（Fresh subagents by default。延命は未コミット変更や実行中プロセスなど移動コストが高い状態のときだけ）。子への固有の指示はキックオフ本文に書き、この契約を子ごとに書き直さない。子の報告は「変更内容・検証方法（正確なコマンドと出力）・未カバー範囲」で受け取る。
- ヘッドレスサーバの動作確認は `.agents/skills/verify-my-agents/SKILL.md` の手順に従う。
- 複雑・広範囲な調査・実装・並列検証のタスク分解と委任は `.agents/skills/decompose-and-delegate/SKILL.md` の手順に従う。
- ローカルでの手動実行・動作確認の準備は `.agents/skills/let-me-run/SKILL.md` の手順に従う。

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

# 現在採用中のライブラリ

| ライブラリ | 役割 |
| --- | --- |
| `pydantic-ai-slim` | LLM エージェント実行 |
| `flow-res` | `Result` 型によるエラーハンドリング |
| `httpx2` | Web Push 配信・埋め込み API 呼び出しの非同期 HTTP クライアント |
| `webpush` | RFC 8030 `aes128gcm` 暗号化と VAPID 署名 |
