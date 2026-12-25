# Simulox

**Simulox** は、Windows 向けの **完全ローカル完結・PyTorch / Python 非依存** リアルタイム同時通訳アプリケーションです。  
`duplex.cpp`（Text KV モード）＋ `speech.cpp`（Nemotron 3.5 ASR / Qwen3-TTS）＋ .NET / WebView2 / NAudio の単一ネイティブ構成で、**日本語・英語・中国語・韓国語（4言語・全12方向ペア）** の双方向リアルタイム同時通訳を低遅延で実行します。

---

## 主な特徴

- **4言語双方向リアルタイム同時通訳（`ja` / `en` / `zh` / `ko`）**
  - `duplex.cpp` の単一モデル・2スロット構成（`seq_id=0`: 自分→相手 / `seq_id=1`: 相手→自分）で並列処理。
  - **Turn-per-Commit Text KV ＋ 非破壊 1トークンプローブ (`[W]` / `[C]` / `[F]`)** に加え、句読点・無音確定時の単一パス確定デコードにより、文節単位で即座に順送り翻訳を開始します。
- **文脈ベースの ASR 誤認識・漢字変換ミス自動補正**
  - 日本語の同音異義語誤変換（例: `懐疑→会議`, `飼料→資料`, `後悔→公開`）や中国語・韓国語・英語の音韻誤認識を、会話文脈と発音から LLM が無言で補正して自然に翻訳します。
- **高速・低遅延パイプライン（翻訳確定後 TTFA ~0.25〜0.4秒）**
  - ASR / LLM / TTS を非同期チャネルで完全分離し、連続発話時の滞留チャンクを自動結合（coalescing）することで、早口で話し続けても遅延が蓄積しません。
  - **Qwen3-TTS PCM ストリーミング（`response_format="pcm"`）** により、TTS 初音到達時間を ~20〜45ms まで短縮しています。
- **適応型音声帯域ノイズゲート ＋ Speech-Only AGC**
  - 85Hz ハイパスフィルタ＋300–3400Hz 音声帯域サイドチェイン＋非対称ノイズフロア追従により、BGM やカフェ雑音がある環境でも発話区間のみを抽出します。
  - 発話中のみ動作する上限付き自動ゲイン補正（Speech-Only AGC）により、無音区間の雑音を増幅せずに小音量マイクでも安定した音声認識を実現します。
- **2つのオーディオルーティングモード**
  - **オンライン会議モード (2ch)**: マイク (Ch0) → 仮想マイク (VB-Cable等)、PCループバック (Ch1) → ヘッドホン（原音ダッキング対応）。
  - **対面会話モード (1ch)**: 共通マイク1本＋自動言語判定＋WebRTC AEC3 エコーキャンセル。

---

## 動作要件

- **OS**: Windows 10 (2004 以降) / Windows 11 (x64)
- **ランタイム / SDK**: .NET 11 SDK（ビルド時）、Microsoft Edge WebView2 Runtime
- **GPU（推奨）**: Vulkan 対応 GPU（VRAM 6〜8GB 以上で Gemma 4 E4B + ASR + TTS を高速実行。CPU のみでも動作可能）
- **外部ネイティブバイナリ（別途配置）**:
  - `llama.cpp` Windows バイナリ（`llama.dll`, `ggml*.dll`）: `%LOCALAPPDATA%\Simulox\llama-vulkan\`（または `llama-cpu\`）
  - `speech.cpp`（`speech.exe`）: `%LOCALAPPDATA%\Simulox\speech-cpp\`
  - `duplex.dll`: `third_party/duplex.cpp` から CMake でビルド

---

## ビルド・実行・テスト

```powershell
# ソリューションのビルド
dotnet build Simulox.slnx

# アプリ起動
dotnet run --project src/Simulox.App/Simulox.App.csproj

# ユニットテスト実行（モデル不要・約1秒）
dotnet test tests/Simulox.Core.Tests/Simulox.Core.Tests.csproj --filter "FullyQualifiedName~SimuloxCoreTests"

# 実モデル E2E / 品質 / TTFA / データセットベンチマーク実行
# （ローカルにモデルおよびデータセットが配置されている場合のみ実行されます）
dotnet test tests/Simulox.Core.Tests/Simulox.Core.Tests.csproj
```

---

## ライセンスとモデル利用規約

- **Simulox 本体ソースコード**: [MIT License](LICENSE)
- **サードパーティライブラリ**: [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) を参照してください。
- **AI モデル**: 本リポジトリにモデル重み（`.gguf` 等）や音声データセットは同梱していません。各モデルはユーザー自身が取得し、提供元のライセンス・利用規約（Gemma Terms of Use / NVIDIA Open Model License / Apache-2.0 等）に従ってご利用ください。

---

## 利用上の注意・免責事項

1. **翻訳精度に関する免責**: 本ソフトウェアは無保証（AS IS）で提供されます。リアルタイム同時通訳の性質上、誤認識や誤訳が生じる可能性があるため、医療・法律・契約・安全など正確性が必須となる用途には使用しないでください。
2. **通話・会議音声の取り扱い**: PC 音声ループバック機能（オンライン会議モード）を使用して他者の発話を文字起こし・翻訳する際は、適用される法令・企業規定に従い、**事前に会議参加者の同意**を得てください。
3. **ボイスクローン機能**: 音声プロファイル登録・ボイスクローン機能は、**ご本人の音声または明示的な許可を得た話者の音声のみ**に使用してください。
4. **Windows SmartScreen 警告について**: 未署名のビルド済みバイナリを実行する場合、Windows Defender SmartScreen の警告が表示されることがあります。ソースコードからのセルフビルドを推奨します。
