using System.Diagnostics;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using Simulox.Core.Asr;
using Simulox.Core.Audio;
using Simulox.Core.Config;
using Simulox.Core.Llm;
using Simulox.Core.Tts;
using Xunit.Abstractions;

namespace Simulox.Core.Tests;

/// <summary>
/// Full continuous-audio end-to-end tests:
/// Synthesizes real speech audio for multiple JA/EN sentence patterns (no pre-split text or line breaks),
/// streams audio chunk-by-chunk into speech.exe (Nemotron 3.5 ASR GGUF)
/// -> SimultaneousTranslator (Gemma 4 E4B GGUF, FeedCommittedAsrText + DrainReadyClauses),
/// and verifies real-time early translation start, absence of &lt;turn&gt;/tag leaks, and semantic accuracy.
/// </summary>
public class LiveAudioEndToEndTests(ITestOutputHelper output)
{
    private static readonly string[] ForbiddenLeaks =
    [
        "<turn>", "</turn>", "<turn|>", "<|turn", "<channel", "<|channel",
        "<eos", "<bos>", "<think", "[W]", "[C]", "[F]",
        "[WHITEBOARD]", "Note:", "Assistant:", "User:", "Model:"
    ];

    private sealed record AudioPatternCase(
        string Name,
        string SrcLang,
        string TgtLang,
        string Script,
        int MinChunks,
        bool RequireEarlyStart,
        string[][] ExpectedAnyGroups);

    private static string? FindModel(string relPath)
    {
        string p = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Simulox", "models", relPath);
        return File.Exists(p) ? p : null;
    }

    private static string? FindGemma4Model()
    {
        string? envModel = Environment.GetEnvironmentVariable("SIMULOX_GEMMA4_MODEL");
        if (!string.IsNullOrWhiteSpace(envModel) && File.Exists(envModel))
            return envModel;

        return FindModel(Path.Combine("gemma-4-e4b-q4", "gemma-4-E4B-it-Q4_K_M.gguf"))
            ?? FindModel(Path.Combine("gemma-4-e4b-q4", "gemma-4-e4b-it-Q4_K_M.gguf"));
    }

    private static string? FindDuplexDll()
    {
        string p = Path.GetFullPath(Path.Combine(
            AppContext.BaseDirectory, "..", "..", "..", "..", "..",
            "third_party", "duplex.cpp", "build", "duplex.dll"));
        return File.Exists(p) ? p : null;
    }

    [Fact]
    public async Task LiveContinuousAudio_JaEnMultiPattern_RealTimeStreamingAndQuality()
    {
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();
        string? qwenTtsModel = FindModel(Path.Combine("qwen3-tts-0.6b", "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf"));

        if (llmPath is null || duplexDll is null || speechExe is null || qwenTtsModel is null)
        {
            output.WriteLine("Skipping live audio E2E test: missing Gemma 4 E4B GGUF, duplex.dll, speech.exe, or Qwen3-TTS model.");
            return;
        }

        var cases = new AudioPatternCase[]
        {
            new(
                "JA->EN Colloquial Multi-Clause",
                "ja", "en",
                "え…お兄さん、クリスマスなのに一人で家にこもってアプリ開発してるんですか…？ほかにすること無いんですか…？",
                MinChunks: 2,
                RequireEarlyStart: true,
                ExpectedAnyGroups:
                [
                    ["Christmas", "christmas"],
                    ["alone", "by yourself"],
                    ["app", "develop"],
                    ["nothing else", "else to do", "anything else"]
                ]),
            new(
                "JA->EN Business Multi-Sentence",
                "ja", "en",
                "おはようございます。本日は新製品のリリーススケジュールについて確認します。開発チームの準備は順調に進んでおり、来週の月曜日にテスト版を公開する予定です。",
                MinChunks: 2,
                RequireEarlyStart: true,
                ExpectedAnyGroups:
                [
                    ["morning"],
                    ["schedule", "release"],
                    ["Monday", "next week", "test", "beta"]
                ]),
            new(
                "JA->EN Question (Translate, Not Answer)",
                "ja", "en",
                "もしもし、今そちらの環境で音声はちゃんと聞こえてますか？問題なければ次の議題に進みましょう。",
                MinChunks: 1,
                RequireEarlyStart: true,
                ExpectedAnyGroups:
                [
                    ["hear"],
                    ["next", "topic", "agenda"]
                ]),
            new(
                "EN->JA Narrative Multi-Sentence",
                "en", "ja",
                "You enter your living room, then pause. You feel your mission's momentum, but it is a quiet start. Next, we will review the release schedule for the new product.",
                MinChunks: 2,
                RequireEarlyStart: true,
                ExpectedAnyGroups:
                [
                    ["リビング", "居間"],
                    ["静か"],
                    ["スケジュール", "予定", "日程"]
                ]),
            new(
                "EN->JA Business Multi-Sentence",
                "en", "ja",
                "Good morning everyone. Today we will review the release schedule for our new product. The engineering team is making steady progress, and we plan to launch the beta version next Monday.",
                MinChunks: 2,
                RequireEarlyStart: true,
                ExpectedAnyGroups:
                [
                    ["おはよう"],
                    ["スケジュール", "予定", "日程"],
                    ["ベータ", "beta"],
                    ["月曜", "来週", "次週"]
                ])
        };

        var cfg = new SimuloxConfig
        {
            MyLanguage = "ja",
            PartnerLanguage = "en",
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var ttsHost = new SpeechCppServerHost(
            asrModelSpecOrPath: null,
            numThreads: 2,
            port: 17873,
            ttsModelSpec: qwenTtsModel,
            device: "auto",
            warmup: true);
        using var tts = new SpeechCppQwen3TtsEngine(ttsHost, fixedSeed: 42);
        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17871, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var failures = new List<string>();

        foreach (var c in cases)
        {
            output.WriteLine($"================ {c.Name} ({c.SrcLang.ToUpperInvariant()} -> {c.TgtLang.ToUpperInvariant()}) ================");
            output.WriteLine($"SCRIPT: {c.Script}");

            var rawPcm = new List<float>();
            string srcVoice = SpeechCppServerHost.PickQwen3DefaultVoice(c.SrcLang);
            await foreach (var ch in tts.SynthesizeStreamAsync(c.Script, c.SrcLang, srcVoice))
                rawPcm.AddRange(ch.PcmSamples);

            if (rawPcm.Count == 0)
            {
                failures.Add($"{c.Name}: TTS synthesized 0 samples");
                continue;
            }

            float[] pcm16k = ResampleLinear(rawPcm.ToArray(), tts.SampleRate, 16000);
            long speechDurationMs = (long)(pcm16k.Length * 1000.0 / 16000.0);
            // Append 1.0s trailing silence so the final clause flushes cleanly
            var padded = new float[pcm16k.Length + 16000];
            Array.Copy(pcm16k, padded, pcm16k.Length);
            output.WriteLine($"Audio length: {speechDurationMs / 1000.0:F2}s (+ 1.00s trailing silence)");

            using var asr = new SpeechCppGgufAsrEngine(0, asrHost, c.SrcLang);
            translator.InitializeSlot(0, c.SrcLang, c.TgtLang);

            const int chunkSamples = 5120; // 320ms @ 16kHz
            var translations = new List<TranslationChunkEvent>();
            int silenceMs = 0;
            long simClockMs = 0;
            long? firstTransClockMs = null;
            double sumAsrMs = 0;
            int asrCalls = 0;

            for (int offset = 0; offset < padded.Length; offset += chunkSamples)
            {
                int len = Math.Min(chunkSamples, padded.Length - offset);
                var slice = padded.AsSpan(offset, len);
                simClockMs += (long)(len * 1000.0 / 16000.0);

                float sumSq = 0;
                for (int i = 0; i < len; i++) sumSq += slice[i] * slice[i];
                float rms = MathF.Sqrt(sumSq / len);
                silenceMs = rms < 0.008f ? silenceMs + 320 : 0;

                var swAsr = Stopwatch.StartNew();
                var upd = asr.PushAudio(slice, silenceMs);
                swAsr.Stop();

                if (swAsr.Elapsed.TotalMilliseconds > 5)
                {
                    asrCalls++;
                    sumAsrMs += swAsr.Elapsed.TotalMilliseconds;
                }

                if (!string.IsNullOrEmpty(upd.CommittedDelta) || upd.IsEndpoint)
                {
                    int effSil = upd.IsEndpoint ? Math.Max(silenceMs, 650) : silenceMs;
                    var first = translator.FeedCommittedAsrText(0, upd.CommittedDelta, effSil, simClockMs);
                    if (first is not null && !string.IsNullOrWhiteSpace(first.TranslatedText))
                    {
                        firstTransClockMs ??= simClockMs;
                        translations.Add(first);
                        output.WriteLine($"  [t={simClockMs,5}ms] [{first.Decision,-6}] (probe={first.ProbeMs,3:F0}ms gen={first.GenerateMs,3:F0}ms) SRC='{first.SourceChunk}' => TGT='{first.TranslatedText}'");
                    }

                    foreach (var extra in translator.DrainReadyClauses(0, effSil, simClockMs))
                    {
                        if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                        {
                            firstTransClockMs ??= simClockMs;
                            translations.Add(extra);
                            output.WriteLine($"  [t={simClockMs,5}ms] [{extra.Decision,-6}] (drain probe={extra.ProbeMs,3:F0}ms gen={extra.GenerateMs,3:F0}ms) SRC='{extra.SourceChunk}' => TGT='{extra.TranslatedText}'");
                        }
                    }
                }
            }

            double avgAsrMs = asrCalls > 0 ? sumAsrMs / asrCalls : 0;
            string allTgt = string.Join(" ", translations.Select(t => t.TranslatedText));
            output.WriteLine($"  STATS: chunks={translations.Count}, firstTransAt={firstTransClockMs?.ToString() ?? "N/A"}ms / speechEnd={speechDurationMs}ms, avgAsrMs={avgAsrMs:F0}ms");

            if (translations.Count < c.MinChunks)
                failures.Add($"{c.Name}: expected >= {c.MinChunks} chunks, got {translations.Count} (TGT='{allTgt}')");

            if (c.RequireEarlyStart && (firstTransClockMs is null || firstTransClockMs >= speechDurationMs))
                failures.Add($"{c.Name}: translation did not start before speech ended (first={firstTransClockMs}ms, speechEnd={speechDurationMs}ms)");

            if (translations.Any(t => t.TranslatedText.Trim() is "。" or "." or "…" or ","))
                failures.Add($"{c.Name}: punctuation-only translation emitted");

            foreach (var bad in ForbiddenLeaks)
            {
                if (allTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                    failures.Add($"{c.Name}: forbidden leak '{bad}' in '{allTgt}'");
            }

            foreach (var t in translations)
            {
                if (SimultaneousTranslator.TryTrimRepetitionLoop(t.TranslatedText, out _))
                    failures.Add($"{c.Name}: repetition loop detected in '{t.TranslatedText}'");
            }

            foreach (var group in c.ExpectedAnyGroups)
            {
                if (!group.Any(k => allTgt.Contains(k, StringComparison.OrdinalIgnoreCase)))
                    failures.Add($"{c.Name}: missing expected concept [{string.Join("/", group)}] in '{allTgt}'");
            }
        }

        if (failures.Count > 0)
            output.WriteLine("FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    [Fact]
    public async Task LiveEndToEnd_PostCommitTtfa_Under500ms_AndAsrKanjiCorrection()
    {
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();
        string? qwenTtsModel = FindModel(Path.Combine("qwen3-tts-0.6b", "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf"));

        if (llmPath is null || duplexDll is null || speechExe is null || qwenTtsModel is null)
        {
            output.WriteLine("Skipping live TTFA benchmark: missing Gemma 4 E4B, duplex.dll, speech.exe, or Qwen3-TTS model.");
            return;
        }

        var cfg = new SimuloxConfig
        {
            MyLanguage = "ja",
            PartnerLanguage = "en",
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);
        using var ttsHost = new SpeechCppServerHost(
            asrModelSpecOrPath: null,
            numThreads: 2,
            port: 17872,
            ttsModelSpec: qwenTtsModel,
            device: "auto",
            warmup: true);
        using var ttsEngine = new SpeechCppQwen3TtsEngine(ttsHost);

        var jaClauses = new[]
        {
            "本日の懐疑では、",
            "まず新しい製品の飼料を確認して、",
            "来週テスト版を後悔する予定です。",
            "もしもし音声は聞こえてますか？",
            "問題なければ次の議題に進みましょう。"
        };

        var ttfaList = new List<double>();
        var allOutputs = new List<string>();
        long nowMs = 1000;

        foreach (var clause in jaClauses)
        {
            nowMs += 500;
            var swTotal = Stopwatch.StartNew();
            var events = new List<TranslationChunkEvent>();
            var first = translator.FeedCommittedAsrText(0, clause, currentSilenceMs: 200, nowMs);
            if (first is not null) events.Add(first);
            events.AddRange(translator.DrainReadyClauses(0, currentSilenceMs: 200, nowMs));
            Assert.NotEmpty(events);

            var trans = events[0];
            double llmMs = swTotal.Elapsed.TotalMilliseconds;

            double? firstAudioMs = null;
            int totalSamples = 0;
            await foreach (var chunk in ttsEngine.SynthesizeStreamAsync(
                trans.TranslatedText,
                "en",
                SpeechCppServerHost.PickQwen3DefaultVoice("en")))
            {
                if (firstAudioMs is null && chunk.PcmSamples.Length > 0)
                    firstAudioMs = swTotal.Elapsed.TotalMilliseconds;
                totalSamples += chunk.PcmSamples.Length;
            }

            swTotal.Stop();
            Assert.NotNull(firstAudioMs);
            Assert.True(totalSamples > 0);
            ttfaList.Add(firstAudioMs!.Value);
            allOutputs.AddRange(events.Select(e => e.TranslatedText));

            output.WriteLine(
                $"  TTFA={firstAudioMs.Value,5:F1}ms (LLM={llmMs,5:F1}ms, TTS_1st={firstAudioMs.Value - llmMs,4:F1}ms, total={swTotal.Elapsed.TotalMilliseconds,5:F1}ms, audio={totalSamples / 24000.0:F2}s) SRC='{trans.SourceChunk}' => TGT='{trans.TranslatedText}'");
        }

        string combined = string.Join(" ", allOutputs);
        Assert.Contains("meeting", combined, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("skeptic", combined, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("animal feed", combined, StringComparison.OrdinalIgnoreCase);
        Assert.DoesNotContain("regret", combined, StringComparison.OrdinalIgnoreCase);
        Assert.True(
            combined.Contains("release", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("publish", StringComparison.OrdinalIgnoreCase)
            || combined.Contains("launch", StringComparison.OrdinalIgnoreCase),
            $"Expected release/publish from 後悔: {combined}");

        double avgTtfa = ttfaList.Average();
        double maxTtfa = ttfaList.Max();
        output.WriteLine($"  SUMMARY: avgTTFA={avgTtfa:F1}ms, maxTTFA={maxTtfa:F1}ms (target <= 500ms)");

        Assert.True(avgTtfa <= 500.0, $"Average post-commit TTFA {avgTtfa:F1}ms exceeded 500ms target.");
    }

    [Fact]
    public async Task LiveLoadTest_FastSpeech_FamousNovels_JaAndEn_OnePage()
    {
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();
        string? qwenTtsModel = FindModel(Path.Combine("qwen3-tts-0.6b", "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf"));

        if (llmPath is null || duplexDll is null || speechExe is null || qwenTtsModel is null)
        {
            output.WriteLine("Skipping novel load test: missing Gemma 4 E4B, duplex.dll, speech.exe, or Qwen3-TTS model.");
            return;
        }

        // ~1 page of Osamu Dazai's "Run, Melos!" (走れメロス, public domain, modern orthography for natural TTS reading)
        string[] jaNovelSentences =
        [
            "メロスは激怒した。必ず、あの邪智暴虐の王を除かなければならないと決意した。",
            "メロスには政治がわからない。メロスは、村の牧人である。笛を吹き、羊と遊んで暮らしてきた。けれども邪悪に対しては、人一倍に敏感であった。",
            "今日未明、メロスは村を出発し、野を越え山を越え、遠く離れたこのシラクスの町にやって来た。",
            "メロスには父も、母もない。妻もいない。十六歳の、内気な妹と二人暮らしだ。",
            "この妹は、村のある真面目な牧人を、近々、花婿として迎えることになっていた。結婚式も間近なのである。",
            "メロスは、それゆえ、花嫁の衣装やら祝宴のごちそうやらを買いに、はるばる町にやって来たのだ。",
            "まず、その品々を買い集め、それから都の大通りをぶらぶら歩いた。",
            "メロスには昔からの親友があった。セリヌンティウスである。今はこのシラクスの町で、石工をしている。",
            "その友を、これから訪ねてみるつもりなのだ。久しく会わなかったのだから、訪ねて行くのが楽しみである。",
            "歩いているうちにメロスは、町の様子を怪しく思った。ひっそりしている。もうすでに日も落ちて、町が暗いのは当たり前だが、けれども、なんだか、夜のせいばかりではなく、町全体が、やけに寂しい。"
        ];

        // ~1 page of Lewis Carroll's "Alice's Adventures in Wonderland" Ch.1 (public domain)
        // Synthesized in natural TTS-sized segments then stitched seamlessly into one continuous fast audio stream.
        string[] enNovelSentences =
        [
            "Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do.",
            "Once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it, and what is the use of a book, thought Alice, without pictures or conversations?",
            "So she was considering in her own mind, as well as she could, for the hot day made her feel very sleepy and stupid, whether the pleasure of making a daisy-chain would be worth the trouble of getting up and picking the daisies,",
            "when suddenly a White Rabbit with pink eyes ran close by her.",
            "There was nothing so very remarkable in that; nor did Alice think it so very much out of the way to hear the Rabbit say to itself, Oh dear! Oh dear! I shall be late!",
            "When she thought it over afterwards, it occurred to her that she ought to have wondered at this, but at the time it all seemed quite natural.",
            "But when the Rabbit actually took a watch out of its waistcoat-pocket, and looked at it, and then hurried on, Alice started to her feet,",
            "for it flashed across her mind that she had never before seen a rabbit with either a waistcoat-pocket, or a watch to take out of it.",
            "Burning with curiosity, she ran across the field after it, and fortunately was just in time to see it pop down a large rabbit-hole under the hedge.",
            "In another moment down went Alice after it, never once considering how in the world she was to get out again."
        ];

        var cfg = new SimuloxConfig
        {
            MyLanguage = "ja",
            PartnerLanguage = "en",
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var ttsHost = new SpeechCppServerHost(
            asrModelSpecOrPath: null,
            numThreads: 2,
            port: 17874,
            ttsModelSpec: qwenTtsModel,
            device: "auto",
            warmup: true);
        using var tts = new SpeechCppQwen3TtsEngine(ttsHost, fixedSeed: 42);
        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17875, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var loadCases = new (string Name, string SrcLang, string TgtLang, string[] Sentences, string[][] ExpectedAnyGroups)[]
        {
            (
                "JA->EN Fast Novel Load Test (走れメロス ~1 page)",
                "ja", "en",
                jaNovelSentences,
                [
                    ["Melos", "Meros", "furious", "enraged", "angry"],
                    ["king", "tyrant"],
                    ["shepherd", "village", "sheep"],
                    ["sister", "wedding", "bride"],
                    ["friend", "stonemason", "lonely", "quiet", "dark"]
                ]
            ),
            (
                "EN->JA Fast Novel Load Test (Alice in Wonderland ~1 page)",
                "en", "ja",
                enNovelSentences,
                [
                    ["アリス", "Alice"],
                    ["姉", "妹", "本", "絵", "会話"],
                    ["ウサギ", "うさぎ", "兎", "白"],
                    ["時計", "ポケット", "遅刻", "遅れ"],
                    ["穴", "飛び込", "飛び降り", "追いかけ", "駆け抜け", "落ち", "抜け出"]
                ]
            )
        };

        var failures = new List<string>();
        const float fastSpeechRate = 1.20f; // 1.20x pitch-preserving fast continuous speech

        foreach (var lc in loadCases)
        {
            output.WriteLine($"==================== {lc.Name} ({lc.SrcLang.ToUpperInvariant()} -> {lc.TgtLang.ToUpperInvariant()}, speed={fastSpeechRate:F2}x) ====================");
            var stitched16k = new List<float>();
            string srcVoice = SpeechCppServerHost.PickQwen3DefaultVoice(lc.SrcLang);

            foreach (var sentence in lc.Sentences)
            {
                var sentPcm = new List<float>();
                await foreach (var ch in tts.SynthesizeStreamAsync(sentence, lc.SrcLang, srcVoice))
                    sentPcm.AddRange(ch.PcmSamples);

                if (sentPcm.Count == 0)
                    continue;

                float[] pcm16k = ResampleLinear(sentPcm.ToArray(), tts.SampleRate, 16000);
                float[] trimmed = TrimSilenceEdges(pcm16k, 0.008f, padSamples: 480); // 30ms pad
                float[] spedUp = TimeScaleOla(trimmed, fastSpeechRate, sampleRate: 16000);
                stitched16k.AddRange(spedUp);
                // Minimal 70ms inter-sentence gap to simulate rapid non-stop reading
                stitched16k.AddRange(new float[1120]);
            }

            Assert.True(stitched16k.Count > 16000 * 15, $"{lc.Name}: synthesized audio too short ({stitched16k.Count / 16000.0:F1}s)");

            long speechDurationMs = (long)(stitched16k.Count * 1000.0 / 16000.0);
            // Append 1.0s trailing silence to flush final clause
            stitched16k.AddRange(new float[16000]);
            float[] fullAudio = stitched16k.ToArray();
            output.WriteLine($"Fast speech audio length: {speechDurationMs / 1000.0:F2}s (+1.00s trailing silence), total sentences={lc.Sentences.Length}");

            using var asr = new SpeechCppGgufAsrEngine(0, asrHost, lc.SrcLang);
            translator.InitializeSlot(0, lc.SrcLang, lc.TgtLang);

            const int chunkSamples = 5120; // 320ms @ 16kHz
            var translations = new List<TranslationChunkEvent>();
            int silenceMs = 0;
            long simClockMs = 0;
            double totalAsrMs = 0;
            int asrCalls = 0;
            double totalLlmMs = 0;
            double maxLlmMs = 0;
            var swWall = Stopwatch.StartNew();

            for (int offset = 0; offset < fullAudio.Length; offset += chunkSamples)
            {
                int len = Math.Min(chunkSamples, fullAudio.Length - offset);
                var slice = fullAudio.AsSpan(offset, len);
                simClockMs += (long)(len * 1000.0 / 16000.0);

                float sumSq = 0;
                for (int i = 0; i < len; i++) sumSq += slice[i] * slice[i];
                float rms = MathF.Sqrt(sumSq / len);
                silenceMs = rms < 0.008f ? silenceMs + 320 : 0;

                var swAsr = Stopwatch.StartNew();
                var upd = asr.PushAudio(slice, silenceMs);
                swAsr.Stop();

                if (swAsr.Elapsed.TotalMilliseconds > 5)
                {
                    asrCalls++;
                    totalAsrMs += swAsr.Elapsed.TotalMilliseconds;
                }

                if (!string.IsNullOrEmpty(upd.CommittedDelta) || upd.IsEndpoint)
                {
                    int effSil = upd.IsEndpoint ? Math.Max(silenceMs, 650) : silenceMs;
                    var first = translator.FeedCommittedAsrText(0, upd.CommittedDelta, effSil, simClockMs);
                    if (first is not null && !string.IsNullOrWhiteSpace(first.TranslatedText))
                    {
                        double llmMs = first.ProbeMs + first.GenerateMs;
                        totalLlmMs += llmMs;
                        maxLlmMs = Math.Max(maxLlmMs, llmMs);
                        translations.Add(first);
                        output.WriteLine($"  [t={simClockMs,5}ms] [{first.Decision,-6}] (probe={first.ProbeMs,3:F0}ms gen={first.GenerateMs,3:F0}ms) SRC='{first.SourceChunk}' => TGT='{first.TranslatedText}'");
                    }

                    foreach (var extra in translator.DrainReadyClauses(0, effSil, simClockMs))
                    {
                        if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                        {
                            double llmMs = extra.ProbeMs + extra.GenerateMs;
                            totalLlmMs += llmMs;
                            maxLlmMs = Math.Max(maxLlmMs, llmMs);
                            translations.Add(extra);
                            output.WriteLine($"  [t={simClockMs,5}ms] [{extra.Decision,-6}] (drain probe={extra.ProbeMs,3:F0}ms gen={extra.GenerateMs,3:F0}ms) SRC='{extra.SourceChunk}' => TGT='{extra.TranslatedText}'");
                        }
                    }
                }
            }

            swWall.Stop();
            double avgAsrMs = asrCalls > 0 ? totalAsrMs / asrCalls : 0;
            double avgLlmMs = translations.Count > 0 ? totalLlmMs / translations.Count : 0;
            double totalRtf = swWall.Elapsed.TotalMilliseconds / speechDurationMs;
            string allTgt = string.Join(" ", translations.Select(t => t.TranslatedText));
            int kvPos = kv.GetSeqNextPos(0);

            output.WriteLine($"  LOAD STATS: chunks={translations.Count}, wall={swWall.Elapsed.TotalSeconds:F2}s / audio={speechDurationMs / 1000.0:F2}s (RTF={totalRtf:F2}x), avgAsr={avgAsrMs:F0}ms, avgLlm={avgLlmMs:F0}ms, maxLlm={maxLlmMs:F0}ms, kvPos={kvPos}/{kv.ContextPerSeq}");

            if (translations.Count < 8)
                failures.Add($"{lc.Name}: too few chunks ({translations.Count})");
            if (totalRtf >= 0.85)
                failures.Add($"{lc.Name}: total RTF {totalRtf:F2}x too slow for real-time continuous speech (target < 0.85x)");

            foreach (var bad in ForbiddenLeaks)
            {
                if (allTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                    failures.Add($"{lc.Name}: forbidden leak '{bad}'");
            }

            foreach (var t in translations)
            {
                if (SimultaneousTranslator.TryTrimRepetitionLoop(t.TranslatedText, out _))
                    failures.Add($"{lc.Name}: repetition loop in '{t.TranslatedText}'");
            }

            foreach (var group in lc.ExpectedAnyGroups)
            {
                if (!group.Any(k => allTgt.Contains(k, StringComparison.OrdinalIgnoreCase)))
                    failures.Add($"{lc.Name}: missing concept [{string.Join("/", group)}]");
            }
        }

        if (failures.Count > 0)
            output.WriteLine("LOAD TEST FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    [Fact]
    public async Task LiveContinuousAudio_FourLanguages_MultiRegister_ShortPatterns()
    {
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();
        string? qwenTtsModel = FindModel(Path.Combine("qwen3-tts-0.6b", "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf"));

        if (llmPath is null || duplexDll is null || speechExe is null || qwenTtsModel is null)
        {
            output.WriteLine("Skipping 4-language multi-register audio E2E test: missing models or binaries.");
            return;
        }

        var cases = new AudioPatternCase[]
        {
            new(
                "JA->EN Archaic",
                "ja", "en",
                "拙者はこれより城下町へ向かうでござる。そなたも心して参られよ。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["castle", "town", "head", "going", "careful", "prepare"]]),
            new(
                "JA->EN Slang",
                "ja", "en",
                "マジで今回のアップデート神すぎてすごいね。ワンチャン今年一番バズるんじゃない？",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["update", "amazing", "awesome", "viral", "hit", "buzz"]]),
            new(
                "JA->EN Technical",
                "ja", "en",
                "バルカンバックエンドでキャッシュを量子化すると、メモリ使用量を抑えつつ遅延を大幅に短縮できます。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["cache", "quantiz", "memory", "latency", "delay"]]),
            new(
                "EN->JA Archaic",
                "en", "ja",
                "Hark, good traveler, pray tell what tidings you bring from yonder castle before nightfall.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["旅人", "城", "知らせ", "便り", "日暮れ", "夜"]]),
            new(
                "EN->JA Slang",
                "en", "ja",
                "No cap, this new build is low-key fire, though our old server is totally cooked if traffic spikes.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["ビルド", "サーバー", "トラフィック", "アクセス", "やば", "すご", "最高"]]),
            new(
                "EN->JA Technical",
                "en", "ja",
                "By decoupling the speech recognition and translation workers with a lock-free channel, we eliminated pipeline blocking.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["音声認識", "翻訳", "ワーカー", "パイプライン", "チャネル", "チャンネル", "ブロック"]]),
            new(
                "ZH->JA Standard Business",
                "zh", "ja",
                "大家好。今天我们先确认一下新产品的发布日程，下周计划发布测试版本。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["皆", "みな", "こんにちは", "製品", "スケジュール", "日程", "テスト"]]),
            new(
                "ZH->JA Archaic",
                "zh", "ja",
                "阁下请留步，此事关乎甚大，我们不可轻举妄动。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["お待", "待", "足", "重大", "大事", "軽率", "動", "慎重"]]),
            new(
                "ZH->JA Slang",
                "zh", "ja",
                "这个新功能真的太赞了，不过天天加班内卷太严重了。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["機能", "素晴ら", "最高", "残業", "競争", "厳し", "大変"]]),
            new(
                "ZH->JA Technical",
                "zh", "ja",
                "通过把缓存量化并启用图形处理器加速，我们把首字节延迟降到了三百毫秒以内。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["キャッシュ", "量子化", "GPU", "遅延", "レイテンシ", "300", "三百"]]),
            new(
                "KO->JA Standard Business",
                "ko", "ja",
                "안녕하세요. 오늘은 신제품 출시 일정을 확인하고, 다음 주에 테스트 버전을 배포할 예정입니다.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["こんにちは", "新製品", "スケジュール", "日程", "テスト", "配布", "リリース", "公開"]]),
            new(
                "KO->JA Archaic",
                "ko", "ja",
                "소인은 어명을 받들어 지금 즉시 도성으로 향하겠사옵니다. 부디 몸을 보전하시옵소서.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["命", "都", "向か", "参", "体", "身", "ご自愛", "お気"]]),
            new(
                "KO->JA Slang",
                "ko", "ja",
                "와 이번 업데이트 진짜 대박이고 완전 레전드네, 이거 쓰면 진짜 편하겠다.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["アップデート", "すご", "最高", "レジェンド", "伝説", "便利", "楽"]]),
            new(
                "KO->JA Technical",
                "ko", "ja",
                "스트리밍 오디오 출력과 비동기 파이프라인을 적용해서 실시간 음성 번역 지연 시간을 크게 줄였습니다.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["ストリーミング", "非同期", "パイプライン", "リアルタイム", "音声", "翻訳", "遅延"]])
        };

        var cfg = new SimuloxConfig
        {
            MyLanguage = "ja",
            PartnerLanguage = "en",
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var ttsHost = new SpeechCppServerHost(
            asrModelSpecOrPath: null,
            numThreads: 2,
            port: 17876,
            ttsModelSpec: qwenTtsModel,
            device: "auto",
            warmup: true);
        using var tts = new SpeechCppQwen3TtsEngine(ttsHost, fixedSeed: 42);
        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17877, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var failures = new List<string>();

        foreach (var c in cases)
        {
            output.WriteLine($"================ {c.Name} ({c.SrcLang.ToUpperInvariant()} -> {c.TgtLang.ToUpperInvariant()}) ================");
            output.WriteLine($"SCRIPT: {c.Script}");

            var rawPcm = new List<float>();
            string srcVoice = SpeechCppServerHost.PickQwen3DefaultVoice(c.SrcLang);
            await foreach (var ch in tts.SynthesizeStreamAsync(c.Script, c.SrcLang, srcVoice))
                rawPcm.AddRange(ch.PcmSamples);

            if (rawPcm.Count == 0)
            {
                failures.Add($"{c.Name}: TTS synthesized 0 samples");
                continue;
            }

            float[] pcm16k = ResampleLinear(rawPcm.ToArray(), tts.SampleRate, 16000);
            var padded = new float[pcm16k.Length + 16000];
            Array.Copy(pcm16k, padded, pcm16k.Length);

            using var asr = new SpeechCppGgufAsrEngine(0, asrHost, c.SrcLang);
            translator.InitializeSlot(0, c.SrcLang, c.TgtLang);

            const int chunkSamples = 5120;
            var translations = new List<TranslationChunkEvent>();
            int silenceMs = 0;
            long simClockMs = 0;

            for (int offset = 0; offset < padded.Length; offset += chunkSamples)
            {
                int len = Math.Min(chunkSamples, padded.Length - offset);
                var slice = padded.AsSpan(offset, len);
                simClockMs += (long)(len * 1000.0 / 16000.0);

                float sumSq = 0;
                for (int i = 0; i < len; i++) sumSq += slice[i] * slice[i];
                float rms = MathF.Sqrt(sumSq / len);
                silenceMs = rms < 0.008f ? silenceMs + 320 : 0;

                var upd = asr.PushAudio(slice, silenceMs);
                if (!string.IsNullOrEmpty(upd.CommittedDelta) || upd.IsEndpoint)
                {
                    int effSil = upd.IsEndpoint ? Math.Max(silenceMs, 650) : silenceMs;
                    var first = translator.FeedCommittedAsrText(0, upd.CommittedDelta, effSil, simClockMs);
                    if (first is not null && !string.IsNullOrWhiteSpace(first.TranslatedText))
                    {
                        translations.Add(first);
                        output.WriteLine($"  [t={simClockMs,5}ms] [{first.Decision,-6}] (probe={first.ProbeMs,3:F0}ms gen={first.GenerateMs,3:F0}ms) SRC='{first.SourceChunk}' => TGT='{first.TranslatedText}'");
                    }

                    foreach (var extra in translator.DrainReadyClauses(0, effSil, simClockMs))
                    {
                        if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                        {
                            translations.Add(extra);
                            output.WriteLine($"  [t={simClockMs,5}ms] [{extra.Decision,-6}] (drain probe={extra.ProbeMs,3:F0}ms gen={extra.GenerateMs,3:F0}ms) SRC='{extra.SourceChunk}' => TGT='{extra.TranslatedText}'");
                        }
                    }
                }
            }

            string allTgt = string.Join(" ", translations.Select(t => t.TranslatedText));
            if (translations.Count < c.MinChunks)
                failures.Add($"{c.Name}: expected >= {c.MinChunks} chunks, got {translations.Count}");

            foreach (var bad in ForbiddenLeaks)
            {
                if (allTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                    failures.Add($"{c.Name}: forbidden leak '{bad}' in '{allTgt}'");
            }

            foreach (var t in translations)
            {
                if (SimultaneousTranslator.TryTrimRepetitionLoop(t.TranslatedText, out _))
                    failures.Add($"{c.Name}: repetition loop in '{t.TranslatedText}'");
            }

            foreach (var group in c.ExpectedAnyGroups)
            {
                if (!group.Any(k => allTgt.Contains(k, StringComparison.OrdinalIgnoreCase)))
                    failures.Add($"{c.Name}: missing expected concept [{string.Join("/", group)}] in '{allTgt}'");
            }
        }

        if (failures.Count > 0)
            output.WriteLine("MULTI-REGISTER FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    [Fact]
    public async Task LiveLoadTest_FastSpeech_ChineseAndKorean_OnePage()
    {
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();
        string? qwenTtsModel = FindModel(Path.Combine("qwen3-tts-0.6b", "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf"));

        if (llmPath is null || duplexDll is null || speechExe is null || qwenTtsModel is null)
        {
            output.WriteLine("Skipping ZH/KO novel load test: missing models or binaries.");
            return;
        }

        // ~1 page of Zhu Ziqing's classic essay "The Sight of Father's Back" (背影, public domain)
        string[] zhClassicSentences =
        [
            "我与父亲不相见已二年余了，我最不能忘记的是他的背影。",
            "那年冬天，祖母死了，父亲的差使也交卸了，正是祸不单行的日子。",
            "我从北京到徐州，打算跟着父亲奔丧回家。到徐州见着父亲，看见满院狼藉的东西，又想起祖母，不禁簌簌地流下眼泪。",
            "父亲说，事已如此，不必难过，好在天无绝人之路。",
            "回家变卖典质，父亲还了亏空，又借钱办了丧事。",
            "这些日子，家中光景很是惨淡，一半为了丧事，一半为了父亲赋闲。",
            "丧事完毕，父亲要到南京谋事，我也要回北京念书，我们便同行。",
            "到南京时，有朋友约去游逛，勾留了一日，第二日上午便须渡江到浦口，下午上车北去。",
            "父亲因为事忙，本已说定不送我，叫旅馆里一个熟识的茶房陪我同去。",
            "他再三嘱咐茶房，甚是仔细，但他终于不放心，怕茶房不妥帖，颇踌躇了一会，终于决定还是自己送我去。"
        ];

        // ~1 page of Kim Yu-jeong's classic short story "Camellias" (동백꽃, 1936; author d. 1937, public domain)
        string[] koClassicSentences =
        [
            "오늘도 또 우리 수탉이 막 쫓기었다. 내가 점심을 먹고 나무를 하러 갈 양으로 나올 때이었다.",
            "산으로 올라서려니까 등뒤에서 푸드득 푸드득 하고 닭의 횃소리가 야단이다.",
            "깜짝 놀라서 고개를 돌려 보니 아니나다르랴 두 놈이 또 얼리었다.",
            "점순네 수탉은 덩저리 작은 우리 수탉을 함부로 해내는 것이다.",
            "그것도 그냥 해내는 것이 아니라 푸드득하고 면두를 쪼고 물러섰다가 좀 사이를 두고 푸드득하고 모가지를 쪼았다.",
            "이렇게 멋을 부려 가며 여지없이 닦아 놓는다.",
            "그러면 이 못생긴 것은 쪼일 적마다 주둥이로 땅을 받으며 그 비명이 킥, 킥 할 뿐이다.",
            "물론 미처 아물지도 않은 면두를 또 쪼이어 붉은 선혈은 뚝뚝 떨어진다.",
            "이걸 가만히 내려다보자니 내 대강이가 터져서 피가 흐르는 것같이 두 눈에서 불이 번쩍 난다.",
            "대뜸 지게 막대기를 메고 달려들어 점순네 닭을 후려칠까 하다가 생각을 고쳐먹고 헛매질로 떼어만 놓았다."
        ];

        var cfg = new SimuloxConfig
        {
            MyLanguage = "ja",
            PartnerLanguage = "zh",
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var ttsHost = new SpeechCppServerHost(
            asrModelSpecOrPath: null,
            numThreads: 2,
            port: 17878,
            ttsModelSpec: qwenTtsModel,
            device: "auto",
            warmup: true);
        using var tts = new SpeechCppQwen3TtsEngine(ttsHost, fixedSeed: 42);
        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17879, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var loadCases = new (string Name, string SrcLang, string TgtLang, string[] Sentences, string[][] ExpectedAnyGroups)[]
        {
            (
                "ZH->JA Fast Classic Load Test (背影 ~1 page)",
                "zh", "ja",
                zhClassicSentences,
                [
                    ["父", "お父"],
                    ["背中", "後ろ姿", "背影", "忘れられない", "冬"],
                    ["北京", "南京", "徐州"],
                    ["涙", "祖母", "葬儀", "葬式", "見送"]
                ]
            ),
            (
                "KO->JA Fast Classic Load Test (동백꽃 ~1 page, public domain)",
                "ko", "ja",
                koClassicSentences,
                [
                    ["鶏", "にわとり", "雄鶏", "オンドリ", "鳥"],
                    ["昼食", "昼ご飯", "山", "木"],
                    ["血", "頭", "目", "火"],
                    ["棒", "追い", "叩", "離", "止め"]
                ]
            )
        };

        var failures = new List<string>();
        const float fastSpeechRate = 1.20f;

        foreach (var lc in loadCases)
        {
            output.WriteLine($"==================== {lc.Name} ({lc.SrcLang.ToUpperInvariant()} -> {lc.TgtLang.ToUpperInvariant()}, speed={fastSpeechRate:F2}x) ====================");
            var stitched16k = new List<float>();
            string srcVoice = SpeechCppServerHost.PickQwen3DefaultVoice(lc.SrcLang);

            foreach (var sentence in lc.Sentences)
            {
                var sentPcm = new List<float>();
                await foreach (var ch in tts.SynthesizeStreamAsync(sentence, lc.SrcLang, srcVoice))
                    sentPcm.AddRange(ch.PcmSamples);

                if (sentPcm.Count == 0)
                    continue;

                float[] pcm16k = ResampleLinear(sentPcm.ToArray(), tts.SampleRate, 16000);
                float[] trimmed = TrimSilenceEdges(pcm16k, 0.008f, padSamples: 480);
                float[] spedUp = TimeScaleOla(trimmed, fastSpeechRate, sampleRate: 16000);
                stitched16k.AddRange(spedUp);
                stitched16k.AddRange(new float[1120]); // 70ms gap
            }

            Assert.True(stitched16k.Count > 16000 * 15, $"{lc.Name}: synthesized audio too short ({stitched16k.Count / 16000.0:F1}s)");

            long speechDurationMs = (long)(stitched16k.Count * 1000.0 / 16000.0);
            stitched16k.AddRange(new float[16000]);
            float[] fullAudio = stitched16k.ToArray();
            output.WriteLine($"Fast speech audio length: {speechDurationMs / 1000.0:F2}s (+1.00s trailing silence), total sentences={lc.Sentences.Length}");

            using var asr = new SpeechCppGgufAsrEngine(0, asrHost, lc.SrcLang);
            translator.InitializeSlot(0, lc.SrcLang, lc.TgtLang);

            const int chunkSamples = 5120;
            var translations = new List<TranslationChunkEvent>();
            int silenceMs = 0;
            long simClockMs = 0;
            double totalAsrMs = 0;
            int asrCalls = 0;
            double totalLlmMs = 0;
            double maxLlmMs = 0;
            var swWall = Stopwatch.StartNew();

            for (int offset = 0; offset < fullAudio.Length; offset += chunkSamples)
            {
                int len = Math.Min(chunkSamples, fullAudio.Length - offset);
                var slice = fullAudio.AsSpan(offset, len);
                simClockMs += (long)(len * 1000.0 / 16000.0);

                float sumSq = 0;
                for (int i = 0; i < len; i++) sumSq += slice[i] * slice[i];
                float rms = MathF.Sqrt(sumSq / len);
                silenceMs = rms < 0.008f ? silenceMs + 320 : 0;

                var swAsr = Stopwatch.StartNew();
                var upd = asr.PushAudio(slice, silenceMs);
                swAsr.Stop();

                if (swAsr.Elapsed.TotalMilliseconds > 5)
                {
                    asrCalls++;
                    totalAsrMs += swAsr.Elapsed.TotalMilliseconds;
                }

                if (!string.IsNullOrEmpty(upd.CommittedDelta) || upd.IsEndpoint)
                {
                    int effSil = upd.IsEndpoint ? Math.Max(silenceMs, 650) : silenceMs;
                    var first = translator.FeedCommittedAsrText(0, upd.CommittedDelta, effSil, simClockMs);
                    if (first is not null && !string.IsNullOrWhiteSpace(first.TranslatedText))
                    {
                        double llmMs = first.ProbeMs + first.GenerateMs;
                        totalLlmMs += llmMs;
                        maxLlmMs = Math.Max(maxLlmMs, llmMs);
                        translations.Add(first);
                        output.WriteLine($"  [t={simClockMs,5}ms] [{first.Decision,-6}] (probe={first.ProbeMs,3:F0}ms gen={first.GenerateMs,3:F0}ms) SRC='{first.SourceChunk}' => TGT='{first.TranslatedText}'");
                    }

                    foreach (var extra in translator.DrainReadyClauses(0, effSil, simClockMs))
                    {
                        if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                        {
                            double llmMs = extra.ProbeMs + extra.GenerateMs;
                            totalLlmMs += llmMs;
                            maxLlmMs = Math.Max(maxLlmMs, llmMs);
                            translations.Add(extra);
                            output.WriteLine($"  [t={simClockMs,5}ms] [{extra.Decision,-6}] (drain probe={extra.ProbeMs,3:F0}ms gen={extra.GenerateMs,3:F0}ms) SRC='{extra.SourceChunk}' => TGT='{extra.TranslatedText}'");
                        }
                    }
                }
            }

            swWall.Stop();
            double avgAsrMs = asrCalls > 0 ? totalAsrMs / asrCalls : 0;
            double avgLlmMs = translations.Count > 0 ? totalLlmMs / translations.Count : 0;
            double totalRtf = swWall.Elapsed.TotalMilliseconds / speechDurationMs;
            string allTgt = string.Join(" ", translations.Select(t => t.TranslatedText));
            int kvPos = kv.GetSeqNextPos(0);

            output.WriteLine($"  LOAD STATS: chunks={translations.Count}, wall={swWall.Elapsed.TotalSeconds:F2}s / audio={speechDurationMs / 1000.0:F2}s (RTF={totalRtf:F2}x), avgAsr={avgAsrMs:F0}ms, avgLlm={avgLlmMs:F0}ms, maxLlm={maxLlmMs:F0}ms, kvPos={kvPos}/{kv.ContextPerSeq}");

            if (translations.Count < 8)
                failures.Add($"{lc.Name}: too few chunks ({translations.Count})");
            if (totalRtf >= 0.85)
                failures.Add($"{lc.Name}: total RTF {totalRtf:F2}x too slow for real-time continuous speech (target < 0.85x)");

            foreach (var bad in ForbiddenLeaks)
            {
                if (allTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                    failures.Add($"{lc.Name}: forbidden leak '{bad}'");
            }

            foreach (var t in translations)
            {
                if (SimultaneousTranslator.TryTrimRepetitionLoop(t.TranslatedText, out _))
                    failures.Add($"{lc.Name}: repetition loop in '{t.TranslatedText}'");
            }

            foreach (var group in lc.ExpectedAnyGroups)
            {
                if (!group.Any(k => allTgt.Contains(k, StringComparison.OrdinalIgnoreCase)))
                    failures.Add($"{lc.Name}: missing concept [{string.Join("/", group)}]");
            }
        }

        if (failures.Count > 0)
            output.WriteLine("ZH/KO LOAD TEST FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    [Fact]
    public async Task LiveContinuousAudio_FourLanguages_WithNoiseGateAndBgm()
    {
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();
        string? qwenTtsModel = FindModel(Path.Combine("qwen3-tts-0.6b", "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf"));

        if (llmPath is null || duplexDll is null || speechExe is null || qwenTtsModel is null)
        {
            output.WriteLine("Skipping 4-language BGM/noise gate E2E test: missing models or binaries.");
            return;
        }

        var cases = new AudioPatternCase[]
        {
            new(
                "JA->EN Under BGM + Cafe Noise",
                "ja", "en",
                "本日は新製品のリリーススケジュールを確認します。来週の月曜日にテスト版を公開する予定です。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["schedule", "release"], ["Monday", "next week", "test", "beta"]]),
            new(
                "EN->JA Under BGM + Cafe Noise",
                "en", "ja",
                "Today we will review the release schedule for our new product, and we plan to launch the beta version next Monday.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["スケジュール", "日程", "予定"], ["ベータ", "テスト", "月曜", "来週"]]),
            new(
                "ZH->JA Under BGM + Cafe Noise",
                "zh", "ja",
                "大家好，今天我们先确认一下新产品的发布日程，下周计划发布测试版本。",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["新製品", "製品", "スケジュール", "日程"], ["テスト", "来週", "公開", "リリース"]]),
            new(
                "KO->JA Under BGM + Cafe Noise",
                "ko", "ja",
                "안녕하세요. 오늘은 신제품 출시 일정을 확인하고 다음 주에 테스트 버전을 배포할 예정입니다.",
                MinChunks: 1,
                RequireEarlyStart: false,
                ExpectedAnyGroups: [["新製品", "製品", "スケジュール", "日程"], ["テスト", "来週", "配布", "公開", "リリース"]])
        };

        var cfg = new SimuloxConfig
        {
            MyLanguage = "ja",
            PartnerLanguage = "en",
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var ttsHost = new SpeechCppServerHost(
            asrModelSpecOrPath: null,
            numThreads: 2,
            port: 17880,
            ttsModelSpec: qwenTtsModel,
            device: "auto",
            warmup: true);
        using var tts = new SpeechCppQwen3TtsEngine(ttsHost, fixedSeed: 42);
        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17881, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var failures = new List<string>();
        var rng = new Random(777);

        foreach (var c in cases)
        {
            output.WriteLine($"================ {c.Name} ({c.SrcLang.ToUpperInvariant()} -> {c.TgtLang.ToUpperInvariant()}) ================");
            var rawPcm = new List<float>();
            string srcVoice = SpeechCppServerHost.PickQwen3DefaultVoice(c.SrcLang);
            await foreach (var ch in tts.SynthesizeStreamAsync(c.Script, c.SrcLang, srcVoice))
                rawPcm.AddRange(ch.PcmSamples);

            Assert.NotEmpty(rawPcm);
            float[] speech16k = ResampleLinear(rawPcm.ToArray(), tts.SampleRate, 16000);

            // Pad with 1.5s intro BGM + 1.5s outro BGM and mix continuous BGM + café noise across the entire audio
            const int padSamples = 16000 + 8000; // 1.5s
            var noisy = new float[padSamples + speech16k.Length + padSamples];
            Array.Copy(speech16k, 0, noisy, padSamples, speech16k.Length);

            float pinkState = 0f;
            for (int i = 0; i < noisy.Length; i++)
            {
                double t = i / 16000.0;
                // Continuous synth BGM (bass 98Hz + pad 196Hz/294Hz) + pink café noise (RMS ~0.032, 4x above static 0.008 threshold)
                float white = (float)(rng.NextDouble() * 2.0 - 1.0);
                pinkState = 0.92f * pinkState + 0.08f * white;
                float bgm = 0.038f * MathF.Sin((float)(2 * Math.PI * 98.0 * t))
                          + 0.014f * MathF.Sin((float)(2 * Math.PI * 196.0 * t))
                          + 0.008f * MathF.Sin((float)(2 * Math.PI * 294.0 * t))
                          + 0.045f * pinkState;
                noisy[i] = Math.Clamp(noisy[i] + bgm, -1f, 1f);
            }

            var noiseGate = new Simulox.Core.Audio.AdaptiveSpeechNoiseGate(sampleRate: 16000);
            using var asr = new SpeechCppGgufAsrEngine(0, asrHost, c.SrcLang);
            translator.InitializeSlot(0, c.SrcLang, c.TgtLang);

            const int chunkSamples = 5120; // 320ms
            var translations = new List<TranslationChunkEvent>();
            int silenceMs = 0;
            long simClockMs = 0;
            int introClosedChunks = 0;
            int outroClosedChunks = 0;

            for (int offset = 0; offset < noisy.Length; offset += chunkSamples)
            {
                int len = Math.Min(chunkSamples, noisy.Length - offset);
                var buf = noisy.AsSpan(offset, len).ToArray();
                simClockMs += (long)(len * 1000.0 / 16000.0);

                var gateRes = noiseGate.ProcessInPlace(buf);
                silenceMs = gateRes.IsSpeechActive ? 0 : silenceMs + 320;

                if (offset < padSamples - chunkSamples && !gateRes.IsSpeechActive) introClosedChunks++;
                if (offset >= padSamples + speech16k.Length + chunkSamples && !gateRes.IsSpeechActive) outroClosedChunks++;

                var upd = asr.PushAudio(buf, silenceMs);
                if (!string.IsNullOrEmpty(upd.CommittedDelta) || upd.IsEndpoint)
                {
                    int effSil = upd.IsEndpoint ? Math.Max(silenceMs, 650) : silenceMs;
                    var first = translator.FeedCommittedAsrText(0, upd.CommittedDelta, effSil, simClockMs);
                    if (first is not null && !string.IsNullOrWhiteSpace(first.TranslatedText))
                    {
                        translations.Add(first);
                        output.WriteLine($"  [t={simClockMs,5}ms] [{first.Decision,-6}] (floor={gateRes.NoiseFloorRms:F3}) SRC='{first.SourceChunk}' => TGT='{first.TranslatedText}'");
                    }
                    foreach (var extra in translator.DrainReadyClauses(0, effSil, simClockMs))
                    {
                        if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                        {
                            translations.Add(extra);
                            output.WriteLine($"  [t={simClockMs,5}ms] [{extra.Decision,-6}] (drain) SRC='{extra.SourceChunk}' => TGT='{extra.TranslatedText}'");
                        }
                    }
                }
            }

            string allTgt = string.Join(" ", translations.Select(t => t.TranslatedText));
            output.WriteLine($"  GATE STATS: chunks={translations.Count}, introClosed={introClosedChunks}, outroClosed={outroClosedChunks}, finalFloor={noiseGate.NoiseFloorRms:F3}");

            if (introClosedChunks < 2 || outroClosedChunks < 2)
                failures.Add($"{c.Name}: noise gate failed to stay closed during intro/outro BGM (intro={introClosedChunks}, outro={outroClosedChunks})");
            if (translations.Count < c.MinChunks)
                failures.Add($"{c.Name}: expected >= {c.MinChunks} chunks, got {translations.Count}");

            foreach (var bad in ForbiddenLeaks)
            {
                if (allTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                    failures.Add($"{c.Name}: forbidden leak '{bad}' in '{allTgt}'");
            }
            foreach (var group in c.ExpectedAnyGroups)
            {
                if (!group.Any(k => allTgt.Contains(k, StringComparison.OrdinalIgnoreCase)))
                    failures.Add($"{c.Name}: missing expected concept [{string.Join("/", group)}] in '{allTgt}'");
            }
        }

        if (failures.Count > 0)
            output.WriteLine("BGM/NOISE GATE FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    /// <summary>
    /// Opt-in live WASAPI Loopback test for real YouTube / PC playback verification.
    /// Activated only when SIMULOX_LIVE_LOOPBACK_LANG is set (e.g. "ja", "en", "zh", "ko").
    /// </summary>
    [Fact]
    public async Task LiveYouTubeLoopback_CaptureAndTranslate_FromSystemAudio()
    {
        string? srcLangEnv = Environment.GetEnvironmentVariable("SIMULOX_LIVE_LOOPBACK_LANG");
        if (string.IsNullOrWhiteSpace(srcLangEnv))
        {
            output.WriteLine("Skipping live YouTube loopback test (set SIMULOX_LIVE_LOOPBACK_LANG=ja|en|zh|ko to run).");
            return;
        }

        string srcLang = SupportedLanguages.Normalize(srcLangEnv, "ja");
        string tgtLang = SupportedLanguages.Normalize(
            Environment.GetEnvironmentVariable("SIMULOX_LIVE_LOOPBACK_TGT"),
            srcLang == "ja" ? "en" : "ja");
        int captureSeconds = int.TryParse(Environment.GetEnvironmentVariable("SIMULOX_LIVE_LOOPBACK_SEC"), out int s)
            ? Math.Clamp(s, 8, 60)
            : 20;

        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();
        Assert.True(llmPath is not null && duplexDll is not null && speechExe is not null, "Missing local models or binaries.");

        var cfg = new SimuloxConfig
        {
            MyLanguage = srcLang,
            PartnerLanguage = tgtLang,
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath!;
        cfg.Models.DuplexDllPath = duplexDll!;

        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17882, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);
        translator.InitializeSlot(0, srcLang, tgtLang);
        using var asr = new SpeechCppGgufAsrEngine(0, asrHost, srcLang);
        var noiseGate = new AdaptiveSpeechNoiseGate(sampleRate: 16000);

        // Capture live system render audio via WASAPI Loopback
        using var enumerator = new MMDeviceEnumerator();
        var renderDev = enumerator.GetDefaultAudioEndpoint(DataFlow.Render, Role.Multimedia);
        output.WriteLine($"Capturing WASAPI Loopback from '{renderDev.FriendlyName}' for {captureSeconds}s ({srcLang.ToUpperInvariant()} -> {tgtLang.ToUpperInvariant()})...");

        var captured16k = new List<float>(captureSeconds * 16000);
        var captureLock = new object();

        using var recorder = new WasapiRecorderBuilder()
            .WithDevice(renderDev)
            .WithLoopbackCapture()
            .Build();

        recorder.DataAvailable += (buffer, _, _, _) =>
        {
            if (buffer.IsEmpty) return;
            var fmt = recorder.WaveFormat;
            int ch = Math.Max(1, fmt.Channels);
            float[] mono;
            if (fmt.Encoding == WaveFormatEncoding.IeeeFloat && fmt.BitsPerSample == 32)
            {
                int frames = buffer.Length / (4 * ch);
                mono = new float[frames];
                for (int f = 0; f < frames; f++)
                {
                    float sum = 0;
                    for (int c = 0; c < ch; c++)
                        sum += BitConverter.ToSingle(buffer.Slice((f * ch + c) * 4, 4));
                    mono[f] = sum / ch;
                }
            }
            else if (fmt.BitsPerSample == 16)
            {
                int frames = buffer.Length / (2 * ch);
                mono = new float[frames];
                for (int f = 0; f < frames; f++)
                {
                    float sum = 0;
                    for (int c = 0; c < ch; c++)
                        sum += BitConverter.ToInt16(buffer.Slice((f * ch + c) * 2, 2)) / 32768f;
                    mono[f] = sum / ch;
                }
            }
            else return;

            float[] pcm16k = fmt.SampleRate == 16000 ? mono : ResampleLinear(mono, fmt.SampleRate, 16000);
            lock (captureLock) captured16k.AddRange(pcm16k);
        };

        recorder.StartRecording();
        await Task.Delay(captureSeconds * 1000);
        recorder.StopRecording();

        float[] audio;
        lock (captureLock) audio = captured16k.ToArray();

        // Append 1.0s trailing silence so final clause flushes cleanly
        var padded = new float[audio.Length + 16000];
        Array.Copy(audio, padded, audio.Length);

        double rawSq = 0;
        foreach (var v in audio) rawSq += v * v;
        float rawRms = audio.Length > 0 ? MathF.Sqrt((float)(rawSq / audio.Length)) : 0f;
        output.WriteLine($"Captured {audio.Length / 16000.0:F2}s of live loopback audio (rawRMS={rawRms:F4})");
        Assert.True(audio.Length >= 16000 * 5 && rawRms > 0.002f, $"Loopback audio was silent or too short (len={audio.Length}, rms={rawRms:F4})");

        const int chunkSamples = 5120; // 320ms
        var translations = new List<TranslationChunkEvent>();
        int silenceMs = 0;
        long simClockMs = 0;
        int gateOpenChunks = 0;
        int gateClosedChunks = 0;
        double sumAsrMs = 0;
        int asrCalls = 0;

        for (int offset = 0; offset < padded.Length; offset += chunkSamples)
        {
            int len = Math.Min(chunkSamples, padded.Length - offset);
            var buf = padded.AsSpan(offset, len).ToArray();
            simClockMs += (long)(len * 1000.0 / 16000.0);

            var gateRes = noiseGate.ProcessInPlace(buf);
            if (gateRes.IsSpeechActive) gateOpenChunks++;
            else gateClosedChunks++;
            silenceMs = gateRes.IsSpeechActive ? 0 : silenceMs + 320;

            var swAsr = Stopwatch.StartNew();
            var upd = asr.PushAudio(buf, silenceMs);
            swAsr.Stop();
            if (swAsr.Elapsed.TotalMilliseconds > 5)
            {
                asrCalls++;
                sumAsrMs += swAsr.Elapsed.TotalMilliseconds;
            }

            if (!string.IsNullOrEmpty(upd.CommittedDelta) || upd.IsEndpoint)
            {
                int effSil = upd.IsEndpoint ? Math.Max(silenceMs, 650) : silenceMs;
                var first = translator.FeedCommittedAsrText(0, upd.CommittedDelta, effSil, simClockMs);
                if (first is not null && !string.IsNullOrWhiteSpace(first.TranslatedText))
                {
                    translations.Add(first);
                    output.WriteLine($"  [t={simClockMs,5}ms] [{first.Decision,-6}] (probe={first.ProbeMs,3:F0}ms gen={first.GenerateMs,3:F0}ms floor={gateRes.NoiseFloorRms:F3}) SRC='{first.SourceChunk}' => TGT='{first.TranslatedText}'");
                }
                foreach (var extra in translator.DrainReadyClauses(0, effSil, simClockMs))
                {
                    if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                    {
                        translations.Add(extra);
                        output.WriteLine($"  [t={simClockMs,5}ms] [{extra.Decision,-6}] (drain probe={extra.ProbeMs,3:F0}ms gen={extra.GenerateMs,3:F0}ms) SRC='{extra.SourceChunk}' => TGT='{extra.TranslatedText}'");
                    }
                }
            }
        }

        double avgAsrMs = asrCalls > 0 ? sumAsrMs / asrCalls : 0;
        output.WriteLine($"  YOUTUBE LOOPBACK STATS ({srcLang}->{tgtLang}): chunks={translations.Count}, gateOpen={gateOpenChunks}, gateClosed={gateClosedChunks}, avgAsrMs={avgAsrMs:F0}ms, finalFloor={noiseGate.NoiseFloorRms:F4}");
        Assert.NotEmpty(translations);
    }

    private static float[] TrimSilenceEdges(float[] pcm, float rmsThreshold, int padSamples)
    {
        const int frame = 320; // 20ms @ 16kHz
        int nFrames = pcm.Length / frame;
        if (nFrames == 0) return pcm;

        int firstActive = -1;
        int lastActive = -1;
        for (int f = 0; f < nFrames; f++)
        {
            float sumSq = 0;
            int baseIdx = f * frame;
            for (int i = 0; i < frame; i++) sumSq += pcm[baseIdx + i] * pcm[baseIdx + i];
            if (MathF.Sqrt(sumSq / frame) >= rmsThreshold)
            {
                if (firstActive < 0) firstActive = f;
                lastActive = f;
            }
        }

        if (firstActive < 0) return pcm;
        int start = Math.Max(0, firstActive * frame - padSamples);
        int end = Math.Min(pcm.Length, (lastActive + 1) * frame + padSamples);
        return pcm[start..end];
    }

    /// <summary>
    /// Pitch-preserving overlap-add (WSOLA-lite) time-scale modification to accelerate speech rate
    /// without distorting formant pitch for ASR.
    /// </summary>
    private static float[] TimeScaleOla(float[] input, float speed, int sampleRate)
    {
        if (speed <= 1.01f || input.Length < sampleRate / 10)
            return input;

        int winLen = sampleRate / 25; // 40ms window (640 samples @ 16kHz)
        int synHop = winLen / 2;      // 20ms synthesis hop (50% overlap)
        int anaHop = (int)Math.Round(synHop * speed);
        int searchRadius = sampleRate / 200; // +-5ms cross-correlation search

        int outEst = (int)(input.Length / speed) + winLen;
        var output = new float[outEst];
        var norm = new float[outEst];
        var hann = new float[winLen];
        for (int i = 0; i < winLen; i++)
            hann[i] = 0.5f * (1f - MathF.Cos(2f * MathF.PI * i / (winLen - 1)));

        int inPos = 0;
        int outPos = 0;
        while (inPos + winLen <= input.Length && outPos + winLen <= output.Length)
        {
            int bestIn = inPos;
            if (outPos > 0)
            {
                int lo = Math.Max(0, inPos - searchRadius);
                int hi = Math.Min(input.Length - winLen, inPos + searchRadius);
                float bestScore = float.NegativeInfinity;
                for (int cand = lo; cand <= hi; cand += 2)
                {
                    float corr = 0;
                    for (int k = 0; k < synHop; k += 2)
                        corr += output[outPos + k] * input[cand + k];
                    if (corr > bestScore)
                    {
                        bestScore = corr;
                        bestIn = cand;
                    }
                }
            }

            for (int i = 0; i < winLen; i++)
            {
                float w = hann[i];
                output[outPos + i] += input[bestIn + i] * w;
                norm[outPos + i] += w;
            }

            inPos = bestIn + anaHop;
            outPos += synHop;
        }

        int finalLen = Math.Min(outPos + synHop, output.Length);
        var result = new float[finalLen];
        for (int i = 0; i < finalLen; i++)
            result[i] = norm[i] > 1e-4f ? output[i] / norm[i] : output[i];
        return result;
    }

    private static float[] ResampleLinear(float[] input, int srcRate, int dstRate)
    {
        if (input.Length == 0 || srcRate == dstRate) return input;
        double ratio = (double)dstRate / srcRate;
        int outLen = Math.Max(1, (int)(input.Length * ratio));
        var output = new float[outLen];
        for (int i = 0; i < outLen; i++)
        {
            double pos = i / ratio;
            int idx = (int)pos;
            double frac = pos - idx;
            float s0 = input[Math.Min(idx, input.Length - 1)];
            float s1 = input[Math.Min(idx + 1, input.Length - 1)];
            output[i] = (float)(s0 + (s1 - s0) * frac);
        }
        return output;
    }
}
