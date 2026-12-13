LLME（LLM with Emotion）開発ロードマップ

本ドキュメントは、AIコーディングエージェント（Antigravity）を用いて、ローカルLLMの内部表現に直接干渉する感情モデル LLME（LLM with Emotion） を段階的に実装するための設計・開発ロードマップです。

1. プロジェクト概要とアーキテクチャ

プロンプトによる「感情の演技」ではなく、**モデルの隠れ層（中間層）への感情ベクトル注入（Activation Steering）**と、内部欲求（ホメオスタシス）・エピソード記憶・睡眠時学習を組み合わせ、内側から思考と態度が変容するAIを構築します。

3層脳アーキテクチャ

大脳皮質（Cortex）：メインの対話・思考モデル。推論時に中間層へ感情ベクトルをリアルタイム加算する。

大脳辺縁系（Limbic System）：内部状態（機嫌・寂しさ・信頼・疲労など）の数値管理、時間経過による遅延評価、ユーザー発言の感情刺激スコア算出を行う。

海馬（Hippocampus）：感情の重み付きエピソード記憶の保存・検索、およびアイドル時のLoRA追加学習（睡眠による記憶定着）を行う。

2. ターゲット環境と技術スタック

ハードウェア前提

GPU: NVIDIA RTX 6000 Ada（VRAM 47.5GB）

VRAM運用方針: 初期検証ではモデル内部の挙動を安定させるため、大脳皮質モデルは量子化なしの BF16 でロードする（Denseモデル推奨）。

技術スタック

言語: Python 3.11+

推論・フック制御: torch, transformers, accelerate

感情ベクトル抽出: repeng または PyTorch register_forward_hook による自前実装（PCA / Mean Difference）

記憶DB: qdrant-client（ローカルインメモリ / ディスク永続化モード）＋ 日本語Embeddingモデル

睡眠時学習: unsloth / peft（LoRA）

API / デバッグUI: fastapi, uvicorn, streamlit（または gradio）

推奨ベースモデル（Dense構成）

大脳皮質: Qwen3 Swallow 8B（BF16: 約16GB）または Gemma 4 12B（BF16: 約24GB）

大脳辺縁系（刺激評価用）: 4Bクラスの軽量ローカルモデル（4bit: 約3〜4GB）

3. 推奨ディレクトリ構成

llme/
├── configs/
│   └── config.yaml          # モデルパス、感情パラメータ初期値、層指定など
├── data/
│   ├── contrast_pairs/      # 感情ベクトル抽出用の対比データセット（JSON）
│   └── vectors/             # 抽出・保存済みの感情ベクトル（.pt）
├── src/
│   ├── cortex/
│   │   ├── model.py         # ベースモデルのロードと推論管理
│   │   ├── steering.py      # register_forward_hook による感情ベクトル注入
│   │   └── extractor.py     # 対比データから感情ベクトルを抽出するスクリプト
│   ├── limbic/
│   │   ├── state.py         # ホメオスタシス（内部状態）と時間経過の遅延評価
│   │   └── evaluator.py     # ユーザー発言から感情変動値を算出する軽量評価器
│   ├── hippocampus/
│   │   ├── memory.py        # 感情重み付きエピソード記憶の保存・検索（Qdrant）
│   │   └── sleep_train.py   # 高インパクト記憶の抽出とUnslothによるLoRA更新
│   ├── engine.py            # 3層を統合するメインパイプライン
│   └── api.py               # FastAPIサーバー
├── ui/
│   └── app.py               # リアルタイム感情モニター付きチャットUI（Streamlit）
├── tests/
└── requirements.txt

4. フェーズ別開発ロードマップ

Phase 1: 環境構築とベースモデル疎通

RTX 6000 Ada上でベースモデルをBF16ロードし、推論とVRAM使用量を確認する。

[ ] 仮想環境構築と torch（CUDA対応）、transformers、accelerate 等のインストール

[ ] src/cortex/model.py の実装（ベースモデルをBF16でロードし、シンプルなテキスト生成を確認）

[ ] 推論時のVRAM消費量と生成速度（tokens/sec）を計測するベンチマークスクリプト作成

完了条件: スクリプト実行で日本語の自然な応答が返り、VRAM使用量が想定内（25GB以下）に収まっていること。

Phase 2: 感情ベクトル抽出とActivation Steering（コア検証）

プロンプトを1文字も変えずに、中間層へのベクトル加算だけで口調・態度が変わることを確認する。

[ ] data/contrast_pairs/ に感情対比データセットを作成（例：joy vs sadness, affection vs hostility, calm vs anxiety 各50〜100ペア）

[ ] src/cortex/extractor.py を実装し、対象レイヤー（モデル中間層：例 10〜20層目）の隠れ状態差分から感情ベクトルを抽出し .pt で保存

[ ] src/cortex/steering.py を実装（register_forward_hook を用い、係数 alpha を掛けて隠れ層へ加算するコンテキストマネージャ）

[ ] CLIテスト：同じ質問（「おはよう」）に対し、係数 alpha を -1.5 〜 +1.5 で変化させて出力の変容を確認

完了条件: システムプロンプトに感情指示を書かず、係数変更のみで明確かつ破綻なく口調・態度が変化すること。

Phase 3: 大脳辺縁系（ホメオスタシス・刺激評価）の実装

会話内容と放置時間によって感情パラメータが自律的に揺らぐループを構築する。

[ ] src/limbic/state.py の実装

内部パラメータ定義：mood（機嫌）, loneliness（寂しさ）, trust（信頼）, energy（元気）

遅延評価ロジック：前回更新からの経過時間に応じて loneliness 上昇、mood の基準値回帰を計算

[ ] src/limbic/evaluator.py の実装

ユーザー発言と現在の内部状態を受け取り、各パラメータの増減値（JSON）を返す軽量LLM評価器

[ ] 内部パラメータを steering.py の感情ベクトル係数（alpha）へマッピングする変換関数の実装

[ ] 推論パラメータ（temperature / top_p）の動的連動ロジック追加

完了条件: ユーザーの発言（褒める／無視する／謝る）や擬似的な時間経過によって内部数値が変動し、次ターンの発話態度が自然に変化すること。

Phase 4: 海馬（エピソード記憶と想起）の統合

感情が大きく揺れた出来事を記憶し、関連する会話で想起できるようにする。

[ ] src/hippocampus/memory.py の実装（ローカルQdrant＋日本語Embeddingモデル）

[ ] 記憶保存時に「発言要約」「タイムスタンプ」「その時の感情インパクト（パラメータ変動幅の絶対値）」をメタデータとして保存

[ ] 記憶検索ロジックの実装（意味的類似度 × 感情インパクト × 時間減衰 の複合スコアで上位3件を想起）

[ ] src/engine.py にて「記憶の想起 → 辺縁系の評価 → 感情ベクトル注入 → 応答生成 → 記憶保存」の一連のパイプラインを統合

完了条件: 過去の特定の出来事（例：以前怒らせた話題）に再び触れた際、関連記憶が想起されて感情パラメータと応答に反映されること。

Phase 5: 可視化デバッグUIとAPI化

ブラックボックスになりがちな「AIの脳内」をリアルタイムに観測・調整できる環境を作る。

[ ] src/api.py の実装（POST /v1/chat, GET /v1/state, POST /v1/debug/override_state）

[ ] ui/app.py（Streamlit）の実装

左ペイン：チャット画面

右ペイン：感情パラメータのリアルタイムグラフ、注入中のベクトル係数、想起された記憶ログ、時間経過シミュレーター（+1時間／+24時間ボタン）

完了条件: UI上で会話しながら感情の変化をリアルタイム観測でき、時間経過ボタンで「放置されて拗ねる」挙動をデモできること。

Phase 6: 睡眠時記憶定着（継続学習プロトタイプ）

経験の蓄積によってモデルの重み自体が少しずつ育つ仕組みを実装する。

[ ] src/hippocampus/sleep_train.py の実装

Qdrantから感情インパクトが高い会話ログを抽出し、対話形式の学習データセットへ自動変換

unsloth を用いて軽量LoRAアダプタを数分で追加学習・保存

[ ] src/cortex/model.py に、起動時または睡眠完了後に最新LoRAアダプタを動的ロードする機能を追加

完了条件: 睡眠バッチ実行後、プロンプトに記憶を入れなくても過去の重要な好みや関係性が応答に滲み出ること。

5. Antigravity向け 実装ガイドライン（制約・注意点）

Denseモデルを厳守する: Activation Steeringの安定性を確保するため、Phase 1〜5ではMoEモデルを使用せずDenseモデルを使用する。

Hookのリーク防止: register_forward_hook は必ず try ... finally またはコンテキストマネージャ（with文）でラップし、推論終了ごとに handle.remove() を確実に呼ぶこと。

係数のクリッピング（崩壊防止）: 感情ベクトルの加算係数 alpha が大きすぎると出力が文字化け・反復崩壊するため、安全域（例：-2.0 <= alpha <= 2.0）で必ずクリッピングすること。

VRAM管理: 推論時は torch.inference_mode() を徹底し、Phase 6の睡眠時学習を実行する際は、必要に応じて評価用モデルを一時アンロードし torch.cuda.empty_cache() を呼ぶこと。

単体テストの優先: 各フェーズごとに tests/ 配下へ最小限の動作確認スクリプトを作り、次フェーズへ進む前にパスさせること。