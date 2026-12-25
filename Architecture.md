# Simulox — Windows 完全ローカル多言語リアルタイム同時通訳アプリ 設計書

## 1. 概要と設計思想

**Simulox** は、`duplex.cpp` の Text KV モードを中核に据えた、**Windows 向け・完全ローカル完結・PyTorch 非依存**の多言語リアルタイム同時通訳アプリケーションです。
VRAM が少ない（4〜6GB）または無い（iGPU / CPU のみ、RAM 8〜16GB）一般的な Windows PC でも実用速度で破綻なく動作することを前提に、以下の 4 本柱で設計します。

1. **ネイティブ単一プロセス構成（C# .NET 11 + WebView2 + NAudio + C ABI P/Invoke）**
   - Python / PyTorch ランタイムを一切排除し、WASAPI ループバック・仮想マイク出力・WebRTC AEC3・音声ダッキングを NAudio + ネイティブ DLL で低ジッタ制御します。
   - UI は `DuplexKit` と統一された **Google Material Design 3 ライトテーマ**（`#f8f9fa` ベース / `#ffffff` サーフェス / `#1a73e8` アクセント）の HTML/CSS/JS を WebView2 に埋め込みます。
2. **Text KV 追記 ＋ 非破壊 1 トークンプローブによる同時通訳（Turn-per-Commit）**
   - ASR の未確定仮認識はホスト側バッファに留め、**LocalAgreement-2** で確定したテキストのみを KV へ追記（過去 ASR トークンの書き直しロールバックは行わない）。
   - イベント駆動の 1 トークンプローブ（`[W]` / `[C]` / `[F]`）で「待機・先行順送り訳・文末確定」を判断し、プローブ分のみを即座にロールバックします。
3. **ASR / TTS は CPU 固定、LLM のみ環境スケール ＋ 明示的スレッド配分**
   - ASR（`Nemotron 3.5 ASR Streaming 0.6B` INT8 / フォールバック `SenseVoiceSmall` INT8）と TTS（`NeuTTS Mini 1` Q8_0 GGUF）は CPU 固定で動作。
   - LLM のみ環境（CPU のみ / iGPU・少 VRAM Vulkan / ミドル VRAM）に応じてモデルと GPU オフロードをスケールし、スレッド数上限を明示制御してコンテキストスイッチ地獄を防ぎます。
4. **単一モデル・双方向スロット分離（`seq_id=0 / 1`）＋ 安全な軽量コンパクション**
   - 1 つの `duplex.cpp` インスタンス内で `seq_id=0`（自分→相手）と `seq_id=1`（相手→自分）を並列管理し、文末確定済みの直近対訳ログのみを軽量に相互共有します。

---

## 2. 全体アーキテクチャ

```mermaid
flowchart TD
    subgraph AudioIn["音声入力層 (NAudio / WASAPI)"]
        Mic["Ch0: マイク (WASAPI Capture)"]
        Loop["Ch1: PC音声 (WASAPI Loopback)\n※オンライン会議モード時"]
        AEC["WebRTC APM (AEC3 ネイティブ DLL)\n※対面1chモード時: スピーカー参照と消去"]
        Mic --> AEC
    end

    subgraph ASR["CPU 固定 ASR 層 (sherpa-onnx C API)"]
        ASR0["IStreamingAsr Ch0\nNemotron 3.5 ASR 0.6B INT8\n(560ms チャンク / LocalAgreement-2)"]
        ASR1["IStreamingAsr Ch1\n(フォールバック: SenseVoiceSmall INT8)"]
    end

    subgraph Brain["単一 LLM エンジン (Simulox fork duplex_kv.dll / Text KV)"]
        Sched["イベント駆動プローブ調停器\n(句読点 / 200ms無音 / 600-800ms経過)\n単一 Mutex で seq_id=0/1 を直列調停"]
        S0["seq_id=0 (自分 → 相手)\nSystem + Glossary + 履歴 + 確定ASR追記\n1-token Probe: [W] / [C] / [F]"]
        S1["seq_id=1 (相手 → 自分)\nSystem + Glossary + 履歴 + 確定ASR追記\n1-token Probe: [W] / [C] / [F]"]
        CtxSync["軽量文脈共有バッファ\n(文末[F]確定の直近対訳のみ相互注入)"]
        Sched --> S0
        Sched --> S1
        S0 <--> CtxSync
        S1 <--> CtxSync
    end

    subgraph TTS["CPU 固定 TTS 層 (NeuTTS Mini 1 C Library / Q8_0 GGUF)"]
        TTS0["NeuTTS Worker Ch0\nストリーミング PCM + Word Timings"]
        TTS1["NeuTTS Worker Ch1\n事前登録ボイスクローン / 内蔵プリセット"]
    end

    subgraph AudioOut["音声出力・ダッキング層 (NAudio / WASAPI Out)"]
        Out0["仮想マイク出力 (VB-Cable 等)\n※対面モード時はスピーカーへ統合"]
        Mix1["原音ダッキングミキサー\n翻訳音声 100% + PC原音 10〜20%"]
        Out1["ヘッドホン / スピーカー出力"]
        Mix1 --> Out1
    end

    subgraph UI["UI 層 (WebView2 / Material Design 3 Light Theme)"]
        WebUI["リアルタイム字幕 (Word Timings ハイライト)\n同時/逐次切替・Glossary・音声プロファイル・モデル管理"]
    end

    AEC --> ASR0
    Loop --> ASR1
    Loop -.->|"原音ダッキング用 (10-20%)"| Mix1
    ASR0 -->|"確定チャンク"| Sched
    ASR1 -->|"確定チャンク"| Sched
    S0 -->|"順送り訳テキスト"| TTS0
    S1 -->|"順送り訳テキスト"| TTS1
    TTS0 --> Out0
    TTS1 --> Mix1
    Out1 -.->|"AEC3 参照信号 (対面1ch時)"| AEC
    TTS0 -.->|"Word Timings + 再生位置同期"| WebUI
    TTS1 -.->|"Word Timings + 再生位置同期"| WebUI
    ASR0 -.->|"仮認識/確定字幕"| WebUI
    ASR1 -.->|"仮認識/確定字幕"| WebUI
```

---

## 3. 技術スタックとリポジトリ構成

### 3.1 確定技術スタック

| 層 | 採用技術 | 実行デバイス | 備考 |
| --- | --- | --- | --- |
| **アプリホスト / オーケストレーション** | **C# (.NET 11)** (WinForms/WPF + WebView2) | CPU | PyTorch / Python 非依存。`LibraryImport` による高速 P/Invoke |
| **UI** | **WebView2** (HTML / CSS / ES Modules) | GPU/CPU | `DuplexKit` と同じ Google Material Design 3 ライトテーマ |
| **音声 I/O・ミキシング** | **NAudio** (WASAPI Capture / Loopback / Out) | CPU | デバイス個別指定、VB-Cable 出力、10〜20% 原音ダッキング |
| **エコーキャンセル (AEC)** | **WebRTC APM (AEC3)** ネイティブ C++ DLL | CPU | 対面 1ch モード常時組み込み（設定で再生中ミュート切替も可） |
| **ASR** | **sherpa-onnx** (`Nemotron 3.5 ASR Streaming 0.6B` INT8) | **CPU 固定** | 560ms チャンク、自動言語判定・句読点。`SenseVoiceSmall` INT8 差し替え可 |
| **LLM** | **`duplex.cpp` (Simulox サブモジュール/フォーク)** | **環境スケール** | CPU: `LFM3-1.7B` / `Qwen3.5-2B` (Q4)、Vulkan: `Qwen3.5-2B/4B/9B`, `Gemma 4 12B`。Thinking 強制 OFF |
| **TTS** | **NeuTTS Mini 1** (64-bit Windows C Lib, ~80MB Q8_0 GGUF) | **CPU 固定** | 9 言語対応、ストリーミング合成、Word timings、事前登録ボイスクローン |

### 3.2 `duplex.cpp` フォークでの ABI 互換拡張（`third_party/duplex.cpp`）

親リポジトリ `d:\src\duplex.cpp` には手を入れず、Simulox 側のフォーク／サブモジュールとして以下の最小限の ABI 拡張を加えます。

- `duplex_kv_create_params`（または `duplex_kv_create_params_v2`）への追加フィールド：
  - `int32_t n_threads`: 生成（単一トークン decode）時の CPU スレッド数上限
  - `int32_t n_threads_batch`: Prefill / バッチ処理時の CPU スレッド数上限
  - `int32_t kv_cache_type_k` / `int32_t kv_cache_type_v`: KV キャッシュ量子化（既定 `GGML_TYPE_Q8_0`）
- ハイブリッド / SSM モデル（`LFM3-1.7B` 等）対応：
  - `duplex_kv_supports_partial_rollback()` が `0` を返すモデルでは、1 トークンプローブ直前に `duplex_kv_state_seq_save` → プローブ実行 → `duplex_kv_state_seq_load` で非破壊巻き戻しを行うフォールバック経路をホスト側（`DuplexKvEngine`）に実装します。

### 3.3 ディレクトリ構成（`d:\src\Simulox`）

```text
Simulox/
├── Architecture.md
├── Simulox.sln
├── third_party/
│   ├── duplex.cpp/              # Simulox フォーク (n_threads / q8_0 KV 拡張)
│   └── webrtc-aec3-shim/        # WebRTC APM (AEC3) 薄い C ABI ラッパー DLL
├── src/
│   ├── Simulox.Core/            # 同時通訳ステートマシン・KVプロトコル・Glossary・設定・モデル管理
│   │   ├── Asr/                 # IStreamingAsr, LocalAgreement2, NemotronAsr, SenseVoiceAsr
│   │   ├── Llm/                 # DuplexKvNative (P/Invoke), SimultaneousTranslator, ProbeScheduler, KvCompactor
│   │   ├── Tts/                 # INeuTtsEngine, NeuTtsNative, VoiceProfileStore, WordTimingSync
│   │   ├── Audio/               # WasapiRouter, Meeting2ChPipeline, FaceToFace1ChPipeline, DuckingMixer, WebRtcAec3Native
│   │   └── Models/              # HardwareProfiler, ModelCatalog, ModelDownloader
│   ├── Simulox.App/             # .NET 11 デスクトップホスト (WebView2 + Bridge + Tray)
│   └── Simulox.Ui/              # Material Design 3 ライトテーマ Web UI (HTML/CSS/JS)
└── tests/
    └── Simulox.Core.Tests/      # LocalAgreement2, Probe判定, Compaction, WordTiming ユニットテスト
```

---

## 4. コア同時通訳メカニズム設計

### 4.1 ASR 確定チャンク切り出し（LocalAgreement-2）

ASR 訂正による過去 KV ロールバックを完全に排除するため、ホスト側に `LocalAgreementStabilizer` を置きます。

1. `Nemotron 3.5 ASR Streaming 0.6B`（560ms チャンク）から得られる仮認識テキスト列 $H_t$ と直前 $H_{t-1}$ の最長共通接頭辞（LCP）を単語／文字境界（日本語・中国語は文字単位、欧文・韓国語は空白境界）で算出。
2. 既確定オフセット以降で 2 連続一致した部分を **確定チャンク（Committed Text）** として即時抽出し、LLM の KV へ追記。
3. 末尾の未確定部分はホスト側バッファに留め、UI にはグレー（`--text-muted`）で仮表示する。
4. **句読点（`。！？.!?`）またはエンドポイント（VAD 無音）** が検出された時点で、残りの未確定バッファを強制フラッシュして KV へ追記。
5. `SenseVoiceSmall` INT8 フォールバック時も、スライド窓認識結果を同じ `LocalAgreementStabilizer` に通すことで上位層（LLM）のロジックを 100% 共通化します。

### 4.2 Turn-per-Commit による Text KV 追記 ＋ 非破壊 1 トークンプローブ

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Accumulating: 確定ASRチャンク到着 (userターン開始・追記)
    Accumulating --> Accumulating: 追加チャンク追記 / Probe=[W] (seq_rm巻き戻し)
    Accumulating --> Probing: イベント発火\n(句読点 / 200ms無音 / 600-800ms経過)
    Probing --> Accumulating: [W] Wait (ロールバックして待機)
    Probing --> Committing: [C] Commit (同時モード時・順送り訳生成)
    Probing --> Finalizing: [F] Final (文末確定・残り訳文を出し切り)
    Committing --> Idle: 順送り訳完了→TTS送出\n(次チャンクは新userターンへ)
    Finalizing --> Idle: ターン完結→TTS送出\n対訳ログを相手スロットへ軽量共有
```

#### プローブ手順（1 ステップあたり CPU でも低負荷）
1. 確定 ASR テキストを `duplex_kv_decode_tokens(..., need_last_logit=0)` で現在の `user` ターン末尾へ追記（現在位置 `pos_before_probe` を記録）。
2. イベント条件（**句読点出現** / **VAD 無音 ≥ 200ms** / **前回プローブから 600〜800ms 経過**）を満たした瞬間のみ、プローブ接尾辞（例: `<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n[` 等、モデルのチャットテンプレートに自動適合・Thinking 強制閉鎖）を追記（`need_last_logit=1`）。
3. `duplex_kv_get_logits_subset` で `W`, `C`, `F` の 3 トークンロジットのみを取得し、ソフトマックス確率 $P(W), P(C), P(F)$ を算出。
4. 判定ルール：
   - **同時モード（Simultaneous）**:
     - $P(F) \ge \theta_F$（例 0.55）→ `[F]` 確定（そのまま残りの訳文を生成）
     - $P(C) + P(F) \ge \theta_C$（例 0.60）かつ最小チャンク長を満たす → `[C]` 確定（順送り訳を生成）
     - それ以外 → `[W]`（`duplex_kv_seq_rm(seq_id, pos_before_probe, -1)` でプローブ接尾辞のみ即座に巻き戻し、次の確定チャンクを待つ）
   - **逐次モード（Consecutive）**:
     - `[C]` の閾値を極端に上げる（または `[C]` を無効化し `[F]` と長文セーフティ上限のみで確定）ことで、文末確定・高精度訳を優先。
5. `[C]` または `[F]` で訳文を生成するときは、プローブ接尾辞を巻き戻さずそのまま `C]` / `F]` を強制デコードして順送り訳トークンをストリーミング生成し、文節区切りごとに即座に `NeuTTS Mini 1` へ流します。

### 4.3 双方向スロット分離と軽量文脈共有

- 1 つの `duplex_kv_handle` を `n_seq_max = 2`（`kv_unified = 1`, `n_ctx = 4096` または低 RAM 時 `2048`）で初期化。
  - `seq_id = 0`: Ch0（自分 → 相手）
  - `seq_id = 1`: Ch1（相手 → 自分）
- `duplex_kv_handle` はスレッドセーフでないため、C# 側に **優先度付き単一推論キュー（LLM Dispatcher Thread）** を置き、`seq_id=0` と `seq_id=1` の操作（追記・プローブ・1トークン生成）をチャンク単位でインターリーブ実行します。
- **軽量文脈共有**:
  - 片方のスロットで `[F]`（文末確定）が完了した直後、相手スロットが `Idle`（ターン外）になったタイミングで `[Partner said: "..."]` 形式の短い参照行を 1 回だけ追記（または次ターン冒頭に添付）。代名詞や固有名詞の一貫性を保ちつつ、トークン消費を最小化します。

### 4.4 無音アイドル時の安全コンパクション

- 各スロットの消費トークン数が `n_ctx_seq * 0.75` を超え、かつ無音アイドル（例: 800ms 以上発話なし）に入ったタイミングで実行。
- 途中を部分削除する代わりに、**`seq_rm(seq_id, 0, -1)` で対象スロットを一括クリア → `[System Prompt + ユーザー用語集(Glossary) + 直近 4〜6 ターンの対訳]` を一括再 Prefill**。
- これにより、SWA（Sliding Window Attention）や Mamba/Linear Attention を含むハイブリッドモデル（`LFM3`, `Qwen3.5`, `Gemma 4`）でも位置エンコーディングや内部状態が一切破綻しません。

---

## 5. 音声パイプライン・スレッド設計

### 5.1 2 つの音声ルーティングモード

| 機能 | オンライン会議モード（2ch） | 対面会話モード（1ch） |
| --- | --- | --- |
| **入力** | Ch0: 自分のマイク (`WasapiCapture`)<br>Ch1: PC 出力 (`WasapiLoopbackCapture`) | Ch0: 共通マイク 1 本 (`WasapiCapture`) |
| **言語判定** | 固定ペア（例: Ch0=日→英, Ch1=英→日）または自動 | ASR の自動言語判定で言語 A なら `seq_id=0`、言語 B なら `seq_id=1` へ動的振り分け |
| **出力** | Ch0 訳 → 仮想マイク（VB-Cable 等）<br>Ch1 訳 → 自分のヘッドホン（＋PC 原音 10〜20% ダッキング混合） | 両方向の訳 → 共有スピーカー（`WasapiOut`） |
| **回り込み対策** | ヘッドホン分離のため不要 | **WebRTC APM (AEC3)** にスピーカー再生バッファを参照信号として常時供給し、エコー消去（設定で「再生中ミュート」切替も併設） |

### 5.2 TTS 連携（Word Timings 字幕ハイライト ＆ 事前登録ボイスクローン）

- **リアルタイム字幕ハイライト**:
  - `NeuTTS Mini 1` が出力するストリーミング PCM と `WordTiming(word, start_ms, end_ms)` リストを再生キューへペアで登録。
  - `WasapiOut` の実再生サンプルカウンタ（`GetPosition()`）を 30fps（約 33ms）でポーリングし、現在発声中の単語インデックスを WebView2 へ通知して字幕をカラオケ風にハイライトします。
- **ボイスクローン（事前登録方式）**:
  - 設定画面の「ボイスプロファイル」から、マイク録音（5〜8 秒）または WAV ファイル読み込みで話者埋め込みを事前エンコードしてローカル保存（`.neutts-voice` 等）。
  - 本番通話中はエンコード負荷ゼロで、チャンネルごとに「内蔵プリセット声」↔「登録済みクローン声」をワンクリック切替可能。

### 5.3 CPU スレッド配分制御（コンテキストスイッチ防止）

VRAM 無し環境で ASR・LLM・TTS が全コアを奪い合ってレイテンシが崩壊するのを防ぐため、起動時に物理コア数（`Environment.ProcessorCount` / 物理コア取得）を検出し、明示的なスレッド予算を各エンジンへ渡します。

| 環境例（物理/論理コア） | LLM (`duplex.cpp`) | ASR (`sherpa-onnx` × 2ch) | TTS (`NeuTTS`) | Audio/UI 予備 |
| --- | --- | --- | --- | --- |
| **低スペック (4〜6 コア / CPU のみ)** | 2〜3 | 1（Ch0/Ch1 共有プール） | 1 | 残り |
| **標準 (8 コア / CPU のみ)** | 4 | 2 | 2 | OS 調停 |
| **iGPU / Vulkan オフロード (8 コア)** | 2（GPU 主体） | 3 | 2 | 1 |

UI の詳細設定スライダーからユーザーがいつでも手動調整可能にします。

---

## 6. UI / UX 設計（Material Design 3 ライトテーマ）

`DuplexKit` (`ui/style.css`) のカラートークン（`--bg: #f8f9fa`, `--surface: #ffffff`, `--blue: #1a73e8`, `--green: #1e8e3e`, `--amber: #f9ab00`, `--red: #d93025`）を踏襲します。

- **Top App Bar (56px)**:
  - 左: Simulox ロゴ ＋ ルーティングモード切替ピル（`オンライン会議 (2ch)` / `対面会話 (1ch)`）
  - 中央: 翻訳モード切替セグメント（`同時モード [C]` / `逐次モード [F]`）＋ 言語ペア選択（9 言語）
  - 右: 開始／停止 FAB、ステータスバッジ（CPU/Vulkan・TTFA・プローブ状態 `[W]/[C]/[F]`）、設定ドロワーボタン
- **メインビュー**:
  - **2ch 会議モード**: 左右 2 ペイン（左: 自分 Ch0 → 仮想マイク / 右: 相手 Ch1 → ヘッドホン）。各カードに原文（確定＝濃字、仮認識＝グレー）と訳文（**Word Timings 同期ハイライト**）を表示。
  - **1ch 対面モード**: 会話タイムライン（左寄せ＝相手言語、右寄せ＝自分言語）＋ 下部に AEC 状態インジケータ。
- **クイックコントロールバー（下部ドック）**:
  - 原音ダッキングスライダー（0%〜50%、既定 15%）
  - プリセット声 ↔ クローン声 ワンクリック切替トグル
  - ミュートボタン（Ch0 / Ch1 個別）
- **設定ドロワー / タブ**:
  1. **オーディオ**: マイク / ループバック / 仮想マイク / ヘッドホン選択、AEC3 有効/再生中ミュート切替
  2. **モデル管理**: 初回起動時の自動ハードウェア診断（CPU/RAM/Vulkan）＋推奨プリセット自動ダウンロード or ローカルパス指定（ASR / LLM / TTS）
  3. **専門用語集 (Glossary)**: 原語 ↔ 訳語（または読み・説明）のテーブル編集・インポート/エクスポート
  4. **ボイスプロファイル**: 5〜8 秒マイク録音 / WAV 読み込みによる事前ボイスクローン管理
  5. **パフォーマンス**: LLM / ASR / TTS スレッド上限スライダー、`n_ctx`、KV 量子化（`q8_0`）、プローブ閾値微調整

---

## 7. 実装マイルストーン（段階的開発計画）

### Milestone 0: 開発環境・ネイティブ基盤セットアップ
- .NET 11 SDK 導入、`Simulox.sln`（`Simulox.Core` / `Simulox.App` / `Simulox.Ui` / `Simulox.Core.Tests`）作成。
- `third_party/duplex.cpp` に Simulox 用フォークを配置し、`n_threads` / `n_threads_batch` / `kv_cache_type (q8_0)` 拡張を追加して `duplex_kv.dll`（CPU / Vulkan）をビルド。
- `sherpa-onnx` C# バインディング、`NeuTTS Mini 1` 64-bit Windows C ライブラリ、`WebRTC APM (AEC3)` C ラッパー DLL の配置と疎通テスト。

### Milestone 1: MVP — 1ch リアルタイム同時通訳パイプライン（コア検証）
- `NAudio` マイク入力 → `Nemotron 3.5 ASR Streaming 0.6B` (INT8) ＋ `LocalAgreement-2`。
- `DuplexKvEngine` による Turn-per-Commit 実装（イベント駆動 1 トークンプローブ `[W]/[C]/[F]`、`seq_rm` / `state_seq` ロールバック、同時／逐次モード切替、思考モード強制 OFF）。
- `NeuTTS Mini 1` ストリーミング合成 → `WasapiOut` 再生 ＋ Word Timings 字幕ハイライト。
- Material Design 3 ライトテーマの WebView2 基本画面（開始/停止・字幕表示・レイテンシ計測）。
- **完了条件**: マイクに話しかけると 1 秒前後の体感遅延で順送り訳が発声・字幕ハイライトされ、CPU のみ環境でも破綻なく動作すること。

### Milestone 2: 2ch オンライン会議モード ＆ 双方向スロット分離
- `seq_id=0`（マイク→仮想マイク VB-Cable）と `seq_id=1`（WASAPI ループバック→ヘッドホン）の並列調停実装。
- 文末 `[F]` 確定時の軽量文脈共有と、無音アイドル時の安全コンパクション実装。
- PC 原音 10〜20% ダッキングミキサー実装。
- 左右 2 ペイン会議 UI ＋ クイックコントロールバー完成。

### Milestone 3: 1ch 対面会話モード（AEC3）＆ 専門用語集・ボイスクローン
- `WebRTC APM (AEC3)` DLL をスピーカー出力参照付きで統合し、1ch 対面モードの自動言語判定＋回り込み防止を実現。
- 専門用語集（Glossary）管理とシステムプロンプト動的注入。
- 事前登録ボイスクローン（マイク録音 / WAV エンコード・保存・プリセットワンクリック切替）。

### Milestone 4: アプリ内モデルマネージャ ＆ 低スペック最適化・配布パッケージ化
- ハードウェア自動診断（CPU コア数 / RAM / Vulkan GPU）と推奨モデルプリセット自動ダウンロード＋ローカルパス指定 UI。
- `SenseVoiceSmall` INT8 フォールバック ASR 切り替え対応。
- CPU スレッド配分制御 UI と、8 コア CPU のみ / 低 VRAM 環境での長時間連続稼働ベンチマーク（メモリ・遅延・コンパクション検証）。
