using Simulox.Core.Config;
using Simulox.Core.Llm;
using Xunit.Abstractions;

namespace Simulox.Core.Tests;

/// <summary>
/// Real-model automated integration tests using Gemma 4 E4B IT (GGUF) via duplex.dll
/// to verify bidirectional JA &lt;-&gt; EN clause-by-clause simultaneous translation.
/// </summary>
public class LiveTranslationQualityTests(ITestOutputHelper output)
{
    private static readonly string[] ForbiddenLeaks =
    [
        "WHITEBOARD", "Translate ", "DO NOT answer", "Assistant:", "User:", "Model:",
        "Note:", "Note ", "(Note", "Explanation", "Here is",
        "<turn>", "</turn>", "<turn|>", "<|turn", "<channel", "<|channel",
        "<eos", "<bos>", "<think", "[W]", "[C]", "[F]"
    ];

    private static string? FindLocalGemma4AndDuplexDll(out string? duplexDll)
    {
        duplexDll = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "third_party", "duplex.cpp", "build", "duplex.dll"));
        if (!File.Exists(duplexDll))
        {
            string appBin = Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "..", "src", "Simulox.App", "bin", "Debug", "net11.0-windows", "duplex.dll"));
            duplexDll = File.Exists(appBin) ? appBin : null;
        }

        string? envModel = Environment.GetEnvironmentVariable("SIMULOX_GEMMA4_MODEL");
        if (!string.IsNullOrWhiteSpace(envModel) && File.Exists(envModel))
            return envModel;

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string[] candidates =
        [
            Path.Combine(localAppData, "Simulox", "models", "gemma-4-e4b-q4", "gemma-4-E4B-it-Q4_K_M.gguf"),
            Path.Combine(localAppData, "Simulox", "models", "gemma-4-e4b-q4", "gemma-4-e4b-it-Q4_K_M.gguf")
        ];
        return candidates.FirstOrDefault(File.Exists);
    }

    [Fact]
    public void LiveGemma4E4B_JaEnBidirectional_ClauseByClauseStreaming()
    {
        string? modelPath = FindLocalGemma4AndDuplexDll(out string? duplexDll);
        if (modelPath is null || duplexDll is null)
        {
            output.WriteLine("Skipping live Gemma 4 E4B test: local Gemma 4 E4B GGUF or duplex.dll not found.");
            return;
        }

        int gpuLayers = int.TryParse(Environment.GetEnvironmentVariable("SIMULOX_TEST_GPU_LAYERS"), out int gl) ? gl : 99;
        int llmThreads = int.TryParse(Environment.GetEnvironmentVariable("SIMULOX_TEST_LLM_THREADS"), out int lt) ? lt : 4;
        var cfg = new SimuloxConfig
        {
            TranslationMode = TranslationMode.Simultaneous,
            ContextSize = 4096,
            GpuLayers = gpuLayers,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = llmThreads, LlmBatchThreads = llmThreads }
        };
        cfg.Models.LlmModelPath = modelPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var session = new DuplexKvSession(cfg);
        output.WriteLine($"Loaded model: {Path.GetFileName(modelPath)} (arch={session.ModelArchitecture}, partialRollback={session.SupportsPartialRollback}, snapshot={session.SupportsStateSnapshot})");

        // 1) JA -> EN: Question must be translated (NOT answered)
        RunScenario(session, cfg, "ja", "en", "Question JA->EN",
            ["もしもし聞こえてますか？"],
            assertFn: results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.Contains("hear", full, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("Yes, I can", full, StringComparison.OrdinalIgnoreCase);
            });

        // 2) JA -> EN: Multi-clause continuous speech
        RunScenario(session, cfg, "ja", "en", "Long Continuous JA->EN",
            [
                "本日の会議では、",
                "まず新しい製品のリリーススケジュールを確認して、",
                "そのあとでテスト環境で発生している遅延の問題と、",
                "来週までの対応方針について全員で議論したいと思います。"
            ],
            assertFn: results =>
            {
                Assert.True(results.Count >= 3, $"Expected >=3 clause commits, got {results.Count}");
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.Contains("meeting", full, StringComparison.OrdinalIgnoreCase);
                Assert.Contains("schedule", full, StringComparison.OrdinalIgnoreCase);
                Assert.True(full.Contains("delay", StringComparison.OrdinalIgnoreCase) || full.Contains("latency", StringComparison.OrdinalIgnoreCase), $"Missing delay clause: {full}");
                Assert.True(full.Contains("next week", StringComparison.OrdinalIgnoreCase) || full.Contains("upcoming week", StringComparison.OrdinalIgnoreCase), $"Missing next week: {full}");
            });

        // 3) EN -> JA: Dangling preposition waits and merges cleanly
        RunScenario(session, cfg, "en", "ja", "Dangling Preposition EN->JA",
            [
                "Why are we sending our kids around on",
                "diesel buses every morning,",
                "when we could easily upgrade the whole fleet",
                "before the winter semester starts?"
            ],
            assertFn: results =>
            {
                Assert.Contains(results, r => r.SourceChunk.Contains("around on") && r.SourceChunk.Contains("buses"));
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("子供") || full.Contains("子ども"), $"Missing kids: {full}");
                Assert.True(full.Contains("毎朝") || full.Contains("毎日"), $"Missing every morning: {full}");
                Assert.Contains("冬", full);
            });

        // 4) EN -> JA: Clause-by-clause real-time streaming
        RunScenario(session, cfg, "en", "ja", "Clause-by-Clause Streaming EN->JA",
            [
                "You enter your living room,",
                "then pause.",
                "You feel your mission's momentum,",
                "but it's a quiet start."
            ],
            assertFn: results =>
            {
                Assert.True(results.Count >= 3, $"Expected >=3 clause commits, got {results.Count}");
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("リビング") || full.Contains("居間"), $"Missing living room: {full}");
            });

        // 5) JA -> EN: Context-based ASR kanji conversion / homophone error correction
        RunScenario(session, cfg, "ja", "en", "ASR Kanji Error Correction JA->EN",
            [
                "本日の懐疑では、",
                "まず使用書の確認と開発の新築状況を共有して、",
                "テスト環境で懸賞が終わったら新しいサーバーに以降する予定です。"
            ],
            assertFn: results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                // 懐疑 -> 会議 (meeting), NOT skepticism/doubt
                Assert.Contains("meeting", full, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("skeptic", full, StringComparison.OrdinalIgnoreCase);
                // 使用書 -> 仕様書 (specification), 新築 -> 進捗 (progress)
                Assert.True(
                    full.Contains("spec", StringComparison.OrdinalIgnoreCase)
                    || full.Contains("document", StringComparison.OrdinalIgnoreCase),
                    $"Expected specification/document from 使用書: {full}");
                Assert.True(
                    full.Contains("progress", StringComparison.OrdinalIgnoreCase)
                    || full.Contains("status", StringComparison.OrdinalIgnoreCase),
                    $"Expected progress/status from 新築状況: {full}");
                Assert.DoesNotContain("new building", full, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("new construction", full, StringComparison.OrdinalIgnoreCase);
                // 懸賞 -> 検証 (verification/testing), 以降 -> 移行 (migration)
                Assert.True(
                    full.Contains("verif", StringComparison.OrdinalIgnoreCase)
                    || full.Contains("test", StringComparison.OrdinalIgnoreCase),
                    $"Expected verification/testing from 懸賞: {full}");
                Assert.DoesNotContain("sweepstakes", full, StringComparison.OrdinalIgnoreCase);
                Assert.DoesNotContain("prize", full, StringComparison.OrdinalIgnoreCase);
                Assert.True(
                    full.Contains("migrat", StringComparison.OrdinalIgnoreCase)
                    || full.Contains("move", StringComparison.OrdinalIgnoreCase)
                    || full.Contains("transition", StringComparison.OrdinalIgnoreCase)
                    || full.Contains("switch", StringComparison.OrdinalIgnoreCase),
                    $"Expected migration from 以降: {full}");
            });
    }

    private void RunScenario(
        IDuplexKvSession session,
        SimuloxConfig cfg,
        string srcLang,
        string tgtLang,
        string name,
        string[] chunks,
        Action<List<TranslationChunkEvent>> assertFn)
    {
        cfg.MyLanguage = srcLang;
        cfg.PartnerLanguage = tgtLang;
        var translator = new SimultaneousTranslator(session, cfg);

        var produced = new List<TranslationChunkEvent>();
        long nowMs = 1000;

        for (int i = 0; i < chunks.Length; i++)
        {
            bool isLast = i == chunks.Length - 1;
            int silenceMs = isLast ? 700 : 250;
            nowMs += 750;
            var evt = translator.FeedCommittedAsrText(0, chunks[i], silenceMs, nowMs);
            if (evt is not null)
                produced.Add(evt);
            produced.AddRange(translator.DrainReadyClauses(0, silenceMs, nowMs));
        }

        output.WriteLine($"=== {name} ({srcLang} -> {tgtLang}) ===");
        foreach (var p in produced)
        {
            output.WriteLine($"  [{p.Decision}] ({p.ProbeMs:F1}ms + {p.GenerateMs:F1}ms) SRC: {p.SourceChunk}");
            output.WriteLine($"         TGT: {p.TranslatedText}");

            foreach (var bad in ForbiddenLeaks)
                Assert.DoesNotContain(bad, p.TranslatedText, StringComparison.OrdinalIgnoreCase);

            Assert.False(
                SimultaneousTranslator.TryTrimRepetitionLoop(p.TranslatedText, out _),
                $"Repetition loop detected: {p.TranslatedText}");
        }

        assertFn(produced);
    }

    [Fact]
    public void LiveGemma4E4B_FourLanguages_ArchaicSlangTechnicalAndAsrErrors()
    {
        string? modelPath = FindLocalGemma4AndDuplexDll(out string? duplexDll);
        if (modelPath is null || duplexDll is null)
        {
            output.WriteLine("Skipping live 4-language test: local Gemma 4 E4B GGUF or duplex.dll not found.");
            return;
        }

        int gpuLayers = int.TryParse(Environment.GetEnvironmentVariable("SIMULOX_TEST_GPU_LAYERS"), out int gl) ? gl : 99;
        int llmThreads = int.TryParse(Environment.GetEnvironmentVariable("SIMULOX_TEST_LLM_THREADS"), out int lt) ? lt : 4;
        var cfg = new SimuloxConfig
        {
            TranslationMode = TranslationMode.Simultaneous,
            ContextSize = 4096,
            GpuLayers = gpuLayers,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = llmThreads, LlmBatchThreads = llmThreads }
        };
        cfg.Models.LlmModelPath = modelPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var session = new DuplexKvSession(cfg);

        // --- JA -> EN: Archaic, Slang, Technical ---
        RunScenario(session, cfg, "ja", "en", "JA->EN Archaic",
            ["拙者はこれより城下町へ向かうでござる。", "そなたも心して参られよ。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("castle", StringComparison.OrdinalIgnoreCase) || full.Contains("town", StringComparison.OrdinalIgnoreCase), full);
            });

        RunScenario(session, cfg, "ja", "en", "JA->EN Slang",
            ["マジで今回のアプデ神すぎて草。", "ワンチャン今年一番バズるんじゃない？"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("update", StringComparison.OrdinalIgnoreCase) || full.Contains("patch", StringComparison.OrdinalIgnoreCase), full);
                Assert.True(full.Contains("viral", StringComparison.OrdinalIgnoreCase) || full.Contains("hit", StringComparison.OrdinalIgnoreCase) || full.Contains("buzz", StringComparison.OrdinalIgnoreCase) || full.Contains("big", StringComparison.OrdinalIgnoreCase), full);
            });

        RunScenario(session, cfg, "ja", "en", "JA->EN Technical",
            ["VulkanバックエンドでKVキャッシュをQ8_0に量子化すると、", "VRAM使用量を抑えつつP99のTTFAを300ミリ秒以下に短縮できます。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.Contains("Vulkan", full, StringComparison.OrdinalIgnoreCase);
                Assert.Contains("VRAM", full, StringComparison.OrdinalIgnoreCase);
                Assert.True(full.Contains("300", StringComparison.OrdinalIgnoreCase), full);
            });

        // --- EN -> JA: Archaic, Slang, Technical ---
        RunScenario(session, cfg, "en", "ja", "EN->JA Archaic",
            ["Hark, good traveler, pray tell what tidings thou bringest from yonder castle ere nightfall."],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("旅人") || full.Contains("城") || full.Contains("知らせ") || full.Contains("便り"), full);
            });

        RunScenario(session, cfg, "en", "ja", "EN->JA Slang",
            ["No cap, this new build is low-key fire,", "though our old server is totally cooked if traffic spikes."],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("サーバー") || full.Contains("ビルド"), full);
            });

        RunScenario(session, cfg, "en", "ja", "EN->JA Technical",
            ["By decoupling the ASR and LLM workers with a lock-free channel,", "we eliminated pipeline head-of-line blocking and reduced latency."],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("ASR") || full.Contains("LLM") || full.Contains("遅延") || full.Contains("レイテンシ"), full);
            });

        // --- ZH -> JA: ASR Homophone Correction, Archaic, Slang, Technical ---
        RunScenario(session, cfg, "zh", "ja", "ZH->JA ASR Homophone Correction",
            ["在今天的怀疑上，", "我们先确认一下饲料，", "下周计划发步新版本。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.Contains("会議", full);
                Assert.True(full.Contains("資料") || full.Contains("ドキュメント"), full);
                Assert.True(full.Contains("リリース") || full.Contains("公開") || full.Contains("発表"), full);
            });

        RunScenario(session, cfg, "zh", "ja", "ZH->JA Archaic",
            ["阁下请留步，此事关乎甚大，", "吾辈不可轻举妄动。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("お待") || full.Contains("足") || full.Contains("重大") || full.Contains("軽率") || full.Contains("動"), full);
            });

        RunScenario(session, cfg, "zh", "ja", "ZH->JA Slang",
            ["这个新功能真的绝绝子，", "不过天天加班内卷太严重了。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("機能") || full.Contains("残業"), full);
            });

        RunScenario(session, cfg, "zh", "ja", "ZH->JA Technical",
            ["通过把KV缓存量化到8比特并启用Vulkan加速，", "我们在本地GPU上把首字节延迟降到了三百毫秒以内。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.Contains("Vulkan", full, StringComparison.OrdinalIgnoreCase);
                Assert.True(full.Contains("300") || full.Contains("三百"), full);
            });

        // --- KO -> JA: ASR Error Correction, Archaic, Slang, Technical ---
        RunScenario(session, cfg, "ko", "ja", "KO->JA ASR Homophone Correction",
            ["오늘 회이에서는 먼저 신제품 일장을 확인하고,", "다음 주에 테스트 버전을 배표할 예정입니다."],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.Contains("会議", full);
                Assert.True(full.Contains("スケジュール") || full.Contains("日程") || full.Contains("予定"), full);
                Assert.True(full.Contains("配布") || full.Contains("リリース") || full.Contains("公開") || full.Contains("デプロイ"), full);
            });

        RunScenario(session, cfg, "ko", "ja", "KO->JA Archaic",
            ["소인은 어명을 받들어 지금 즉시 도성으로 향하겠사옵니다.", "부디 옥체를 보전하시옵소서."],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("命") || full.Contains("都") || full.Contains("体") || full.Contains("身") || full.Contains("参"), full);
            });

        RunScenario(session, cfg, "ko", "ja", "KO->JA Slang",
            ["와 이번 업데이트 진짜 대박이고 완전 레전드네,", "이거 쓰면 갓생 살 수 있겠다."],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("アップデート") || full.Contains("最高") || full.Contains("神") || full.Contains("レジェンド"), full);
            });

        RunScenario(session, cfg, "ko", "ja", "KO->JA Technical",
            ["스트리밍 PCM 출력과 비동기 워커 파이프라인을 적용해서,", "실시간 음성 번역의 첫 음성 지연 시간을 0.5초 이내로 줄였습니다."],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.Contains("PCM", full, StringComparison.OrdinalIgnoreCase);
                Assert.True(full.Contains("0.5") || full.Contains("500"), full);
            });

        // --- JA -> ZH & JA -> KO Technical ---
        RunScenario(session, cfg, "ja", "zh", "JA->ZH Technical",
            ["音声認識と翻訳処理を非同期パイプラインに分離することで、", "早口で話し続けても遅延が蓄積しなくなりました。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("异步") || full.Contains("管道") || full.Contains("延迟"), full);
            });

        RunScenario(session, cfg, "ja", "ko", "JA->KO Technical",
            ["連続発話でも翻訳が追いつくように、", "推論キューの結合処理とストリーミング音声合成を実装しました。"],
            results =>
            {
                string full = string.Join(" ", results.Select(r => r.TranslatedText));
                Assert.True(full.Contains("스트리밍") || full.Contains("번역") || full.Contains("음성"), full);
            });
    }
}
