using System.Diagnostics;
using System.Text.Json;
using NAudio.Wave;
using Simulox.Core.Asr;
using Simulox.Core.Audio;
using Simulox.Core.Config;
using Simulox.Core.Llm;
using Xunit.Abstractions;

namespace Simulox.Core.Tests;

/// <summary>
/// Real human-speech E2E benchmark tests using:
/// 1. Google FLEURS (JA / EN / ZH / KO parallel real native recordings + human reference translations)
/// 2. TED / MuST-C domain long-form stage talks (real human talks with audience noise & natural pacing)
/// Verifies AdaptiveSpeechNoiseGate + Nemotron 3.5 ASR + Gemma 4 E4B simultaneous translation
/// under both clean and continuous BGM + café noise conditions.
/// </summary>
public class LiveDatasetBenchmarkTests(ITestOutputHelper output)
{
    private static readonly string[] ForbiddenLeaks =
    [
        "<turn>", "</turn>", "<turn|>", "<|turn", "<channel", "<|channel",
        "<eos", "<bos>", "<think", "[W]", "[C]", "[F]",
        "[WHITEBOARD]", "Note:", "Assistant:", "User:", "Model:"
    ];

    private static string DatasetsRoot => Path.Combine(
        Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
        "Simulox", "datasets");

    private static string? FindGemma4Model()
    {
        string? envModel = Environment.GetEnvironmentVariable("SIMULOX_GEMMA4_MODEL");
        if (!string.IsNullOrWhiteSpace(envModel) && File.Exists(envModel))
            return envModel;

        string root = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Simulox", "models", "gemma-4-e4b-q4");
        foreach (string name in new[] { "gemma-4-E4B-it-Q4_K_M.gguf", "gemma-4-e4b-it-Q4_K_M.gguf" })
        {
            string p = Path.Combine(root, name);
            if (File.Exists(p)) return p;
        }
        return null;
    }

    private static string? FindDuplexDll()
    {
        string p = Path.GetFullPath(Path.Combine(
            AppContext.BaseDirectory, "..", "..", "..", "..", "..",
            "third_party", "duplex.cpp", "build", "duplex.dll"));
        return File.Exists(p) ? p : null;
    }

    [Fact]
    public void LiveDataset_GoogleFleurs_FourLanguages_CleanAndNoisyBgm()
    {
        string fleursDir = Path.Combine(DatasetsRoot, "fleurs");
        string manifestPath = Path.Combine(fleursDir, "manifest.json");
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();

        if (!File.Exists(manifestPath) || llmPath is null || duplexDll is null || speechExe is null)
        {
            output.WriteLine("Skipping Google FLEURS dataset test: missing local FLEURS manifest or models.");
            return;
        }

        using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var items = doc.RootElement.EnumerateArray().Take(3).ToList(); // 3 parallel real human recordings per language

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

        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17883, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var pairs = new (string Src, string Tgt)[]
        {
            ("ja", "en"),
            ("en", "ja"),
            ("zh", "ja"),
            ("ko", "ja")
        };

        var failures = new List<string>();
        var rng = new Random(2026);

        foreach (var (srcLang, tgtLang) in pairs)
        {
            output.WriteLine($"==================== Google FLEURS ({srcLang.ToUpperInvariant()} -> {tgtLang.ToUpperInvariant()}) ====================");
            foreach (var item in items)
            {
                string id = item.GetProperty("id").GetString() ?? "";
                var srcObj = item.GetProperty("langs").GetProperty(srcLang);
                var tgtObj = item.GetProperty("langs").GetProperty(tgtLang);
                string wavPath = Path.Combine(fleursDir, srcObj.GetProperty("file").GetString()!);
                string goldSrc = srcObj.GetProperty("text").GetString() ?? "";
                string goldTgt = tgtObj.GetProperty("text").GetString() ?? "";
                if (!File.Exists(wavPath)) continue;

                float[] clean16k = ReadWavMono16k(wavPath);
                // Test both clean and with continuous BGM + café noise on the first clip of each language
                bool addNoise = item.GetProperty("id").GetString() == items[0].GetProperty("id").GetString();

                foreach (bool noisyMode in addNoise ? new[] { false, true } : new[] { false })
                {
                    float[] audio = noisyMode ? MixBgmAndCafeNoise(clean16k, rng) : PadSilence(clean16k, 0.4, 1.0);
                    string tag = noisyMode ? "BGM+NoiseGate" : "Clean+NoiseGate";

                    using var asr = new SpeechCppGgufAsrEngine(0, asrHost, srcLang);
                    var gate = new AdaptiveSpeechNoiseGate(sampleRate: 16000);
                    translator.InitializeSlot(0, srcLang, tgtLang);

                    var (chunks, avgAsrMs, wallSec) = RunStreamingPipeline(audio, gate, asr, translator);
                    string hypSrc = string.Join(" ", chunks.Select(c => c.SourceChunk));
                    string hypTgt = string.Join(" ", chunks.Select(c => c.TranslatedText));
                    double audioSec = clean16k.Length / 16000.0;

                    output.WriteLine($"  [FLEURS id={id} {tag}] ({audioSec:F1}s, wall={wallSec:F2}s, avgAsr={avgAsrMs:F0}ms, chunks={chunks.Count})");
                    output.WriteLine($"    GOLD_SRC: {goldSrc}");
                    output.WriteLine($"    ASR_SRC : {hypSrc}");
                    output.WriteLine($"    GOLD_TGT: {goldTgt}");
                    output.WriteLine($"    HYP_TGT : {hypTgt}");

                    if (chunks.Count == 0 || string.IsNullOrWhiteSpace(hypTgt))
                        failures.Add($"FLEURS {srcLang}->{tgtLang} id={id} ({tag}): empty translation");

                    foreach (var bad in ForbiddenLeaks)
                    {
                        if (hypTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                            failures.Add($"FLEURS {srcLang}->{tgtLang} id={id} ({tag}): forbidden leak '{bad}'");
                    }
                    foreach (var c in chunks)
                    {
                        if (SimultaneousTranslator.TryTrimRepetitionLoop(c.TranslatedText, out _))
                            failures.Add($"FLEURS {srcLang}->{tgtLang} id={id} ({tag}): repetition loop in '{c.TranslatedText}'");
                    }
                }
            }
        }

        if (failures.Count > 0)
            output.WriteLine("FLEURS FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    [Fact]
    public void LiveDataset_TedMustC_LongFormRealTalk_WithNoiseGate()
    {
        string tedDir = Path.Combine(DatasetsRoot, "mustc_ted");
        string manifestPath = Path.Combine(tedDir, "manifest.json");
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();

        if (!File.Exists(manifestPath) || llmPath is null || duplexDll is null || speechExe is null)
        {
            output.WriteLine("Skipping TED/MuST-C long-form test: missing local TED manifest or models.");
            return;
        }

        using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        var talks = doc.RootElement.EnumerateArray().Take(2).ToList(); // Al_Gore + Barry_Schwartz

        var cfg = new SimuloxConfig
        {
            MyLanguage = "en",
            PartnerLanguage = "ja",
            ContextSize = 4096,
            GpuLayers = 99,
            KvCacheType = KvCacheQuantType.Q8_0,
            Threads = new ThreadBudgetConfig { LlmThreads = 4, LlmBatchThreads = 4, AsrThreads = 4, TtsThreads = 2 }
        };
        cfg.NormalizeFixedProfile();
        cfg.Models.LlmModelPath = llmPath;
        cfg.Models.DuplexDllPath = duplexDll;

        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17884, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var failures = new List<string>();
        var targetLangs = new[] { "ja", "zh" }; // First talk EN->JA, second talk EN->ZH

        for (int i = 0; i < talks.Count; i++)
        {
            var talk = talks[i];
            string speaker = talk.GetProperty("speaker").GetString() ?? $"talk_{i}";
            string wavPath = talk.GetProperty("wav").GetString() ?? "";
            string tgtLang = targetLangs[i % targetLangs.Length];
            if (!File.Exists(wavPath)) continue;

            // Stream the first 60 seconds of the real live TED talk
            float[] full16k = ReadWavMono16k(wavPath, maxSeconds: 60.0);
            float[] padded = PadSilence(full16k, 0.2, 1.0);
            double audioSec = full16k.Length / 16000.0;

            output.WriteLine($"==================== TED / MuST-C Real Stage Talk: {speaker} (EN -> {tgtLang.ToUpperInvariant()}, {audioSec:F1}s) ====================");

            using var asr = new SpeechCppGgufAsrEngine(0, asrHost, "en");
            var gate = new AdaptiveSpeechNoiseGate(sampleRate: 16000);
            translator.InitializeSlot(0, "en", tgtLang);

            var (chunks, avgAsrMs, wallSec) = RunStreamingPipeline(padded, gate, asr, translator, logEach: true);
            double rtf = wallSec / Math.Max(1.0, audioSec);
            int kvPos = kv.GetSeqNextPos(0);
            double avgLlmMs = chunks.Count > 0 ? chunks.Average(c => c.ProbeMs + c.GenerateMs) : 0;

            output.WriteLine($"  TED STATS ({speaker} EN->{tgtLang}): chunks={chunks.Count}, wall={wallSec:F2}s / audio={audioSec:F1}s (RTF={rtf:F2}x), avgAsr={avgAsrMs:F0}ms, avgLlm={avgLlmMs:F0}ms, kvPos={kvPos}/{kv.ContextPerSeq}");

            if (chunks.Count < 4)
                failures.Add($"TED {speaker}: too few translation chunks ({chunks.Count})");
            if (rtf >= 0.85)
                failures.Add($"TED {speaker}: RTF {rtf:F2}x exceeded 0.85x");

            string allTgt = string.Join(" ", chunks.Select(c => c.TranslatedText));
            foreach (var bad in ForbiddenLeaks)
            {
                if (allTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                    failures.Add($"TED {speaker}: forbidden leak '{bad}'");
            }
            foreach (var c in chunks)
            {
                if (SimultaneousTranslator.TryTrimRepetitionLoop(c.TranslatedText, out _))
                    failures.Add($"TED {speaker}: repetition loop in '{c.TranslatedText}'");
            }
        }

        if (failures.Count > 0)
            output.WriteLine("TED/MUST-C FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    [Fact]
    public void LiveDataset_MusanRealMusicAndNoise_FourLanguages()
    {
        string fleursDir = Path.Combine(DatasetsRoot, "fleurs");
        string manifestPath = Path.Combine(fleursDir, "manifest.json");
        string musanMusicDir = Path.Combine(DatasetsRoot, "musan", "music");
        string musanNoiseDir = Path.Combine(DatasetsRoot, "musan", "noise");
        string? llmPath = FindGemma4Model();
        string? duplexDll = FindDuplexDll();
        string? speechExe = SpeechCppServerHost.FindSpeechExe();

        if (!File.Exists(manifestPath)
            || !Directory.Exists(musanMusicDir)
            || !Directory.Exists(musanNoiseDir)
            || llmPath is null || duplexDll is null || speechExe is null)
        {
            output.WriteLine("Skipping MUSAN test: missing local FLEURS/MUSAN datasets or models.");
            return;
        }

        string[] musicWavs = Directory.GetFiles(musanMusicDir, "*.wav").OrderBy(p => p).ToArray();
        string[] noiseWavs = Directory.GetFiles(musanNoiseDir, "*.wav").OrderBy(p => p).ToArray();
        if (musicWavs.Length == 0 || noiseWavs.Length == 0)
        {
            output.WriteLine("Skipping MUSAN test: no WAV files found in musan/music or musan/noise.");
            return;
        }

        // Load one real MUSAN Music clip and one real MUSAN Noise clip (first 30s each)
        float[] musanMusic16k = ReadWavMono16k(musicWavs[0], maxSeconds: 30.0);
        float[] musanNoise16k = ReadWavMono16k(noiseWavs[0], maxSeconds: 30.0);

        using var doc = JsonDocument.Parse(File.ReadAllText(manifestPath));
        // Use id=1510 across all 4 languages so JA, EN, ZH, KO are directly comparable under real MUSAN
        var item = doc.RootElement.EnumerateArray().First();
        string id = item.GetProperty("id").GetString() ?? "";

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

        using var asrHost = new SpeechCppServerHost("nemotron-3.5-asr-streaming-0.6b", numThreads: 4, port: 17885, device: "auto", warmup: true);
        using var kv = new DuplexKvSession(cfg);
        var translator = new SimultaneousTranslator(kv, cfg);

        var pairs = new (string Src, string Tgt)[]
        {
            ("ja", "en"),
            ("en", "ja"),
            ("zh", "ja"),
            ("ko", "ja")
        };

        var backgrounds = new (string Label, float[] BgPcm, double SnrDb)[]
        {
            ("MUSAN-Music (+10dB SNR)", musanMusic16k, 10.0),
            ("MUSAN-Noise (+10dB SNR)", musanNoise16k, 10.0)
        };

        var failures = new List<string>();

        foreach (var (srcLang, tgtLang) in pairs)
        {
            var srcObj = item.GetProperty("langs").GetProperty(srcLang);
            var tgtObj = item.GetProperty("langs").GetProperty(tgtLang);
            string wavPath = Path.Combine(fleursDir, srcObj.GetProperty("file").GetString()!);
            string goldSrc = srcObj.GetProperty("text").GetString() ?? "";
            string goldTgt = tgtObj.GetProperty("text").GetString() ?? "";
            if (!File.Exists(wavPath)) continue;

            float[] clean16k = ReadWavMono16k(wavPath);
            output.WriteLine($"==================== MUSAN + FLEURS id={id} ({srcLang.ToUpperInvariant()} -> {tgtLang.ToUpperInvariant()}) ====================");

            foreach (var (bgLabel, bgPcm, snrDb) in backgrounds)
            {
                float[] mixed = MixRealBackgroundAtSnr(clean16k, bgPcm, snrDb, padSec: 1.25);

                using var asr = new SpeechCppGgufAsrEngine(0, asrHost, srcLang);
                var gate = new AdaptiveSpeechNoiseGate(sampleRate: 16000);
                translator.InitializeSlot(0, srcLang, tgtLang);

                var (chunks, avgAsrMs, wallSec) = RunStreamingPipeline(mixed, gate, asr, translator);
                string hypSrc = string.Join(" ", chunks.Select(c => c.SourceChunk));
                string hypTgt = string.Join(" ", chunks.Select(c => c.TranslatedText));
                double audioSec = clean16k.Length / 16000.0;

                output.WriteLine($"  [{bgLabel}] ({audioSec:F1}s, wall={wallSec:F2}s, avgAsr={avgAsrMs:F0}ms, chunks={chunks.Count}, floor={gate.NoiseFloorRms:F4})");
                output.WriteLine($"    GOLD_SRC: {goldSrc}");
                output.WriteLine($"    ASR_SRC : {hypSrc}");
                output.WriteLine($"    GOLD_TGT: {goldTgt}");
                output.WriteLine($"    HYP_TGT : {hypTgt}");

                if (chunks.Count == 0 || string.IsNullOrWhiteSpace(hypTgt))
                    failures.Add($"MUSAN {srcLang}->{tgtLang} [{bgLabel}]: empty translation");

                foreach (var bad in ForbiddenLeaks)
                {
                    if (hypTgt.Contains(bad, StringComparison.OrdinalIgnoreCase))
                        failures.Add($"MUSAN {srcLang}->{tgtLang} [{bgLabel}]: forbidden leak '{bad}'");
                }
                foreach (var c in chunks)
                {
                    if (SimultaneousTranslator.TryTrimRepetitionLoop(c.TranslatedText, out _))
                        failures.Add($"MUSAN {srcLang}->{tgtLang} [{bgLabel}]: repetition loop in '{c.TranslatedText}'");
                }
            }
        }

        if (failures.Count > 0)
            output.WriteLine("MUSAN FAILURES:\n" + string.Join("\n", failures));

        Assert.Empty(failures);
    }

    private static float[] MixRealBackgroundAtSnr(float[] speech16k, float[] bg16k, double targetSnrDb, double padSec)
    {
        int pad = (int)(padSec * 16000);
        int totalLen = pad + speech16k.Length + pad;
        var res = new float[totalLen];
        Array.Copy(speech16k, 0, res, pad, speech16k.Length);

        double sSq = 0;
        foreach (float s in speech16k) sSq += s * s;
        double speechRms = Math.Max(1e-5, Math.Sqrt(sSq / Math.Max(1, speech16k.Length)));

        // Measure background RMS over the slice we will mix
        double bSq = 0;
        int bgLen = Math.Max(1, bg16k.Length);
        for (int i = 0; i < totalLen; i++)
        {
            float b = bg16k[i % bgLen];
            bSq += b * b;
        }
        double bgRms = Math.Max(1e-5, Math.Sqrt(bSq / totalLen));

        // Scale background so 20*log10(speechRms / (bgRms * scale)) == targetSnrDb
        double desiredBgRms = speechRms / Math.Pow(10.0, targetSnrDb / 20.0);
        float scale = (float)(desiredBgRms / bgRms);

        for (int i = 0; i < totalLen; i++)
            res[i] = Math.Clamp(res[i] + bg16k[i % bgLen] * scale, -0.98f, 0.98f);

        return res;
    }

    private (List<TranslationChunkEvent> Chunks, double AvgAsrMs, double WallSec) RunStreamingPipeline(
        float[] audio16k,
        AdaptiveSpeechNoiseGate gate,
        SpeechCppGgufAsrEngine asr,
        SimultaneousTranslator translator,
        bool logEach = false)
    {
        const int chunkSamples = 5120; // 320ms
        var chunks = new List<TranslationChunkEvent>();
        int silenceMs = 0;
        long simClockMs = 0;
        double sumAsrMs = 0;
        int asrCalls = 0;
        var swWall = Stopwatch.StartNew();

        for (int offset = 0; offset < audio16k.Length; offset += chunkSamples)
        {
            int len = Math.Min(chunkSamples, audio16k.Length - offset);
            var buf = audio16k.AsSpan(offset, len).ToArray();
            simClockMs += (long)(len * 1000.0 / 16000.0);

            var gateRes = gate.ProcessInPlace(buf);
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
                    chunks.Add(first);
                    if (logEach)
                        output.WriteLine($"  [t={simClockMs,5}ms] [{first.Decision,-6}] (probe={first.ProbeMs,3:F0}ms gen={first.GenerateMs,3:F0}ms floor={gateRes.NoiseFloorRms:F3}) SRC='{first.SourceChunk}' => TGT='{first.TranslatedText}'");
                }

                foreach (var extra in translator.DrainReadyClauses(0, effSil, simClockMs))
                {
                    if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                    {
                        chunks.Add(extra);
                        if (logEach)
                            output.WriteLine($"  [t={simClockMs,5}ms] [{extra.Decision,-6}] (drain probe={extra.ProbeMs,3:F0}ms gen={extra.GenerateMs,3:F0}ms) SRC='{extra.SourceChunk}' => TGT='{extra.TranslatedText}'");
                    }
                }
            }
        }

        swWall.Stop();
        return (chunks, asrCalls > 0 ? sumAsrMs / asrCalls : 0, swWall.Elapsed.TotalSeconds);
    }

    private static float[] ReadWavMono16k(string path, double? maxSeconds = null)
    {
        using var reader = new AudioFileReader(path);
        int sr = reader.WaveFormat.SampleRate;
        int ch = Math.Max(1, reader.WaveFormat.Channels);
        int maxMono = maxSeconds.HasValue ? (int)(maxSeconds.Value * sr) : int.MaxValue;

        var mono = new List<float>();
        var buf = new float[8192 * ch];
        int read;
        while ((read = reader.Read(buf.AsSpan())) > 0 && mono.Count < maxMono)
        {
            for (int i = 0; i + ch <= read && mono.Count < maxMono; i += ch)
            {
                float sum = 0;
                for (int c = 0; c < ch; c++) sum += buf[i + c];
                mono.Add(sum / ch);
            }
        }

        float[] arr = mono.ToArray();
        if (sr == 16000) return arr;

        double ratio = 16000.0 / sr;
        int outLen = Math.Max(1, (int)(arr.Length * ratio));
        var resampled = new float[outLen];
        for (int i = 0; i < outLen; i++)
        {
            double pos = i / ratio;
            int idx = (int)pos;
            double frac = pos - idx;
            float s0 = arr[Math.Min(idx, arr.Length - 1)];
            float s1 = arr[Math.Min(idx + 1, arr.Length - 1)];
            resampled[i] = (float)(s0 + (s1 - s0) * frac);
        }
        return resampled;
    }

    private static float[] PadSilence(float[] pcm16k, double leadSec, double tailSec)
    {
        int lead = (int)(leadSec * 16000);
        int tail = (int)(tailSec * 16000);
        var res = new float[lead + pcm16k.Length + tail];
        Array.Copy(pcm16k, 0, res, lead, pcm16k.Length);
        return res;
    }

    private static float[] MixBgmAndCafeNoise(float[] pcm16k, Random rng)
    {
        // Scale BGM + café noise relative to the speaker's actual RMS (~+8 dB SNR)
        double sq = 0;
        foreach (float s in pcm16k) sq += s * s;
        float speechRms = Math.Max(0.008f, MathF.Sqrt((float)(sq / Math.Max(1, pcm16k.Length))));
        float noiseScale = Math.Clamp(speechRms * 0.35f, 0.004f, 0.035f);

        const int pad = 20000; // 1.25s intro + 1.25s outro BGM
        var res = new float[pad + pcm16k.Length + pad];
        Array.Copy(pcm16k, 0, res, pad, pcm16k.Length);

        float pink = 0f;
        for (int i = 0; i < res.Length; i++)
        {
            double t = i / 16000.0;
            float white = (float)(rng.NextDouble() * 2.0 - 1.0);
            pink = 0.92f * pink + 0.08f * white;
            float bgm = noiseScale * (0.95f * MathF.Sin((float)(2 * Math.PI * 98.0 * t))
                                    + 0.35f * MathF.Sin((float)(2 * Math.PI * 196.0 * t))
                                    + 1.10f * pink);
            res[i] = Math.Clamp(res[i] + bgm, -1f, 1f);
        }
        return res;
    }
}
