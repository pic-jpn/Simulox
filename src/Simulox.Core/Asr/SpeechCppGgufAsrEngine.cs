using System.Diagnostics;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Runtime.CompilerServices;
using System.Text.Json;
using Simulox.Core.Config;

namespace Simulox.Core.Asr;

/// <summary>
/// Manages a single isolated speech.cpp (`speech.exe serve`) child process on CPU
/// to run GGUF ASR models such as NVIDIA's official `nemotron-3.5-asr-streaming-0.6b.q8_0.gguf`.
/// </summary>
public sealed class SpeechCppServerHost : IDisposable
{
    private readonly Process _process;
    private readonly HttpClient _http;
    private bool _disposed;

    public string TranscriptionsUrl { get; }
    public string SpeechUrl { get; }

    public static string? FindSpeechExe()
    {
        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string[] candidates =
        [
            Path.Combine(AppContext.BaseDirectory, "speech-cpp", "speech.exe"),
            Path.Combine(AppContext.BaseDirectory, "speech.exe"),
            Path.Combine(localAppData, "Simulox", "speech-cpp", "speech.exe"),
            Path.Combine(localAppData, "DuplexKit", "speech-cpp", "speech.exe")
        ];
        return candidates.FirstOrDefault(File.Exists);
    }

    public SpeechCppServerHost(
        string? asrModelSpecOrPath,
        int numThreads,
        int port = 17861,
        string? ttsModelSpec = null,
        IEnumerable<(string Name, string WavPath)>? voiceFiles = null,
        string device = "cpu",
        bool warmup = true)
    {
        string? exe = FindSpeechExe();
        if (exe is null)
        {
            throw new InvalidOperationException(
                "speech.cpp モデルを実行するための speech.exe が見つかりません。\n" +
                "%LOCALAPPDATA%\\Simulox\\speech-cpp\\speech.exe（または DuplexKit\\speech-cpp\\speech.exe）を配置してください。");
        }

        var modelArgs = new List<string>();
        if (!string.IsNullOrWhiteSpace(asrModelSpecOrPath))
        {
            string asrArg = asrModelSpecOrPath;
            if (File.Exists(asrModelSpecOrPath)
                && Path.GetFileName(asrModelSpecOrPath).Contains("nemotron-3.5-asr-streaming-0.6b", StringComparison.OrdinalIgnoreCase))
            {
                asrArg = "nemotron-3.5-asr-streaming-0.6b";
            }
            modelArgs.Add(asrArg.Contains(' ') || asrArg.Contains('\\') ? $"\"{asrArg}\"" : asrArg);
        }

        if (!string.IsNullOrWhiteSpace(ttsModelSpec))
        {
            modelArgs.Add(ttsModelSpec.Contains(' ') || ttsModelSpec.Contains('\\') ? $"\"{ttsModelSpec}\"" : ttsModelSpec);
        }

        if (modelArgs.Count == 0)
            throw new InvalidOperationException("speech.exe に渡す ASR または TTS モデルが指定されていません。");

        var extraVoiceArgs = new List<string>();
        if (voiceFiles is not null)
        {
            foreach (var (name, wav) in voiceFiles)
            {
                if (!string.IsNullOrWhiteSpace(name) && !string.IsNullOrWhiteSpace(wav) && File.Exists(wav))
                    extraVoiceArgs.Add($"--add-voice \"{name}={wav}\"");
            }
        }

        int threads = Math.Max(1, numThreads);
        string modelsJoined = string.Join(" ", modelArgs);
        string voicesJoined = extraVoiceArgs.Count > 0 ? " " + string.Join(" ", extraVoiceArgs) : "";
        string warmupFlag = warmup ? "" : " --no-warmup";
        var psi = new ProcessStartInfo
        {
            FileName = exe,
            Arguments = $"serve {modelsJoined}{voicesJoined} --host 127.0.0.1 --port {port} --device {device} --threads {threads}{warmupFlag}",
            WorkingDirectory = Path.GetDirectoryName(exe)!,
            UseShellExecute = false,
            CreateNoWindow = true,
            RedirectStandardError = true,
            RedirectStandardOutput = true
        };

        _process = Process.Start(psi)
            ?? throw new InvalidOperationException("speech.exe プロセスの起動に失敗しました。");

        // Drain stdout & stderr continuously so the 4KB Windows pipe buffer NEVER fills up and deadlocks speech.exe!
        var recentStderr = new System.Collections.Concurrent.ConcurrentQueue<string>();
        _process.OutputDataReceived += (_, _) => { };
        _process.ErrorDataReceived += (_, e) =>
        {
            if (e.Data is not null)
            {
                recentStderr.Enqueue(e.Data);
                while (recentStderr.Count > 30) recentStderr.TryDequeue(out string? _);
            }
        };
        _process.BeginOutputReadLine();
        _process.BeginErrorReadLine();

        var handler = new SocketsHttpHandler
        {
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            ConnectCallback = async (context, token) =>
            {
                var socket = new Socket(SocketType.Stream, ProtocolType.Tcp) { NoDelay = true };
                try
                {
                    await socket.ConnectAsync(context.DnsEndPoint, token).ConfigureAwait(false);
                    return new NetworkStream(socket, ownsSocket: true);
                }
                catch
                {
                    socket.Dispose();
                    throw;
                }
            }
        };
        _http = new HttpClient(handler) { Timeout = TimeSpan.FromSeconds(60) };
        string healthUrl = $"http://127.0.0.1:{port}/health";
        TranscriptionsUrl = $"http://127.0.0.1:{port}/v1/audio/transcriptions";
        SpeechUrl = $"http://127.0.0.1:{port}/v1/audio/speech";

        // Wait up to 120 seconds (first run may auto-fetch the 0.68 GB speech.cpp Q8_0 model)
        var sw = Stopwatch.StartNew();
        bool ready = false;
        while (sw.Elapsed < TimeSpan.FromSeconds(120))
        {
            if (_process.HasExited)
            {
                Thread.Sleep(50);
                string err = string.Join(Environment.NewLine, recentStderr);
                throw new InvalidOperationException($"speech.exe が起動中に終了しました (code={_process.ExitCode}): {err}");
            }
            try
            {
                using var resp = _http.GetAsync(healthUrl).GetAwaiter().GetResult();
                if (resp.IsSuccessStatusCode)
                {
                    ready = true;
                    break;
                }
            }
            catch { }
            Thread.Sleep(250);
        }

        if (!ready)
        {
            Dispose();
            throw new TimeoutException("speech.exe (GGUF ASR) の起動がタイムアウトしました。");
        }
    }

    public string TranscribeWav(byte[] wavBytes, string languageCode, CancellationToken ct = default)
    {
        if (_disposed || ct.IsCancellationRequested)
            return string.Empty;

        using var form = new MultipartFormDataContent();
        var fileContent = new ByteArrayContent(wavBytes);
        fileContent.Headers.ContentType = new MediaTypeHeaderValue("audio/wav");
        form.Add(fileContent, "file", "chunk.wav");
        if (!string.IsNullOrWhiteSpace(languageCode))
            form.Add(new StringContent(languageCode), "language");

        using var resp = _http.PostAsync(TranscriptionsUrl, form, ct).GetAwaiter().GetResult();
        if (!resp.IsSuccessStatusCode)
            return string.Empty;

        string json = resp.Content.ReadAsStringAsync(ct).GetAwaiter().GetResult();
        using var doc = JsonDocument.Parse(json);
        return doc.RootElement.TryGetProperty("text", out var t) ? (t.GetString()?.Trim() ?? string.Empty) : string.Empty;
    }

    public async Task<byte[]> SynthesizeSpeechWavAsync(string text, string voice, string languageCode, CancellationToken ct = default)
    {
        if (_disposed || ct.IsCancellationRequested || string.IsNullOrWhiteSpace(text))
            return [];

        string payload = JsonSerializer.Serialize(new
        {
            input = text,
            voice = string.IsNullOrWhiteSpace(voice) ? PickQwen3DefaultVoice(languageCode) : voice,
            language = languageCode,
            response_format = "wav"
        });

        using var content = new StringContent(payload, System.Text.Encoding.UTF8, "application/json");
        using var resp = await _http.PostAsync(SpeechUrl, content, ct);
        if (!resp.IsSuccessStatusCode)
            return [];

        return await resp.Content.ReadAsByteArrayAsync(ct);
    }

    /// <summary>
    /// Streams raw 16-bit signed little-endian mono PCM chunks directly from speech.cpp
    /// (`response_format = "pcm"` with `HttpCompletionOption.ResponseHeadersRead`),
    /// achieving ~40-55ms TTFA instead of waiting for full WAV synthesis.
    /// </summary>
    public async IAsyncEnumerable<float[]> SynthesizeSpeechPcmStreamAsync(
        string text,
        string voice,
        string languageCode,
        Action<int>? onSampleRateDetected = null,
        long? seed = null,
        [EnumeratorCancellation] CancellationToken ct = default)
    {
        if (_disposed || ct.IsCancellationRequested || string.IsNullOrWhiteSpace(text))
            yield break;

        var payloadObj = new Dictionary<string, object>
        {
            ["input"] = text,
            ["voice"] = string.IsNullOrWhiteSpace(voice) ? PickQwen3DefaultVoice(languageCode) : voice,
            ["language"] = languageCode,
            ["response_format"] = "pcm"
        };
        if (seed.HasValue)
            payloadObj["seed"] = seed.Value;

        string payload = JsonSerializer.Serialize(payloadObj);

        using var req = new HttpRequestMessage(HttpMethod.Post, SpeechUrl)
        {
            Content = new StringContent(payload, System.Text.Encoding.UTF8, "application/json")
        };

        using var resp = await _http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct).ConfigureAwait(false);
        if (!resp.IsSuccessStatusCode)
            yield break;

        if (resp.Headers.TryGetValues("X-Sample-Rate", out var srVals)
            && int.TryParse(srVals.FirstOrDefault(), out int detectedSr)
            && detectedSr > 0)
        {
            onSampleRateDetected?.Invoke(detectedSr);
        }

        await using var stream = await resp.Content.ReadAsStreamAsync(ct).ConfigureAwait(false);
        byte[] buf = new byte[4096];
        bool hasCarry = false;
        byte carryByte = 0;

        while (!ct.IsCancellationRequested)
        {
            int read = await stream.ReadAsync(buf.AsMemory(0, buf.Length), ct).ConfigureAwait(false);
            if (read <= 0)
                break;

            int offset = 0;
            int totalBytes = read + (hasCarry ? 1 : 0);
            int sampleCount = totalBytes / 2;
            if (sampleCount == 0)
            {
                carryByte = buf[0];
                hasCarry = true;
                continue;
            }

            var samples = new float[sampleCount];
            int sIdx = 0;
            if (hasCarry)
            {
                short first = (short)(carryByte | (buf[0] << 8));
                samples[sIdx++] = first / 32768f;
                offset = 1;
                hasCarry = false;
            }

            while (offset + 1 < read)
            {
                short s = (short)(buf[offset] | (buf[offset + 1] << 8));
                samples[sIdx++] = s / 32768f;
                offset += 2;
            }

            if (offset < read)
            {
                carryByte = buf[offset];
                hasCarry = true;
            }

            yield return samples;
        }
    }

    public static string PickQwen3DefaultVoice(string languageCode) => languageCode.ToLowerInvariant() switch
    {
        "ja" => "ono_anna",
        "ko" => "sohee",
        "zh" => "serena",
        _ => "aiden"
    };

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            if (!_process.HasExited)
                _process.Kill(entireProcessTree: true);
        }
        catch { }
        _process.Dispose();
        _http.Dispose();
    }
}

/// <summary>
/// Streaming ASR adapter backed by `SpeechCppServerHost` (runs NVIDIA Nemotron 3.5 ASR GGUF on CPU)
/// with LocalAgreement-2 stabilization and VAD silence endpoint flushing.
/// </summary>
public sealed class SpeechCppGgufAsrEngine : IStreamingAsr
{
    private readonly int _channelId;
    private readonly SpeechCppServerHost _host;
    private readonly LocalAgreementStabilizer _stabilizer = new();
    private readonly string _expectedLang;
    private readonly bool _isCjk;
    private readonly List<float> _slidingBuffer = [];
    private bool _hasSpeechInBuffer;
    private bool _transcribedDuringCurrentSilence;

    private const int SampleRate = 16000;
    private const int SoftSlidingSamples = (int)(SampleRate * 4.5); // Flush on a brief breath once >= 4.5s
    private const int MaxSlidingSamples = (int)(SampleRate * 7.5);  // Cap at 7.5s of non-stop speech to keep ASR fast

    public SpeechCppGgufAsrEngine(int channelId, SpeechCppServerHost host, string expectedLang)
    {
        _channelId = channelId;
        _host = host;
        _expectedLang = expectedLang;
        _isCjk = SupportedLanguages.Get(expectedLang).IsCjk;
    }

    public AsrUpdateEvent PushAudio(ReadOnlySpan<float> pcm16k, int currentSilenceMs = 0, CancellationToken ct = default)
    {
        if (pcm16k.IsEmpty || ct.IsCancellationRequested)
            return new AsrUpdateEvent(_channelId, "", _stabilizer.PendingHypothesis, _expectedLang, false);

        float energy = 0;
        for (int i = 0; i < pcm16k.Length; i++) energy += pcm16k[i] * pcm16k[i];
        float rms = MathF.Sqrt(energy / pcm16k.Length);
        bool chunkHasSpeech = rms >= 0.0020f;
        if (chunkHasSpeech)
        {
            _hasSpeechInBuffer = true;
            _transcribedDuringCurrentSilence = false;
        }

        if (!_hasSpeechInBuffer)
            return new AsrUpdateEvent(_channelId, "", "", _expectedLang, false);

        foreach (float s in pcm16k)
            _slidingBuffer.Add(s);

        bool maxWindowReached = _slidingBuffer.Count >= MaxSlidingSamples;
        bool softBreathFlush = _slidingBuffer.Count >= SoftSlidingSamples && currentSilenceMs >= 280;
        bool willEndpoint = currentSilenceMs >= 650 || maxWindowReached || softBreathFlush;

        // Skip redundant HTTP transcription on consecutive silent chunks before endpoint
        if (!chunkHasSpeech && _transcribedDuringCurrentSilence && !willEndpoint)
        {
            return new AsrUpdateEvent(_channelId, "", _stabilizer.PendingHypothesis, _expectedLang, false);
        }

        byte[] wav = EncodePcm16Wav(_slidingBuffer, SampleRate);
        string text = _host.TranscribeWav(wav, _expectedLang, ct);
        if (!chunkHasSpeech)
            _transcribedDuringCurrentSilence = true;

        // Only treat real silence pauses as an utterance endpoint.
        // When maxWindowReached fires mid-speech, roll over the audio buffer cleanly WITHOUT
        // setting IsEndpoint=true so the translator does not fake 650ms silence and slice mid-word.
        bool realSilenceEndpoint = (currentSilenceMs >= 650 || softBreathFlush) && !string.IsNullOrWhiteSpace(text);
        bool shouldFlushBuffer = realSilenceEndpoint || maxWindowReached;

        string delta;
        if (shouldFlushBuffer)
        {
            string toFlush = realSilenceEndpoint ? text : StripTentativeTrailingPeriod(text);
            delta = _stabilizer.Flush(toFlush);
        }
        else
        {
            // Offline-style /v1/audio/transcriptions appends a tentative trailing '.' to incomplete clips
            // (e.g. "Net." or "your missions might."). Strip only that unstable trailing '.' while speaking;
            // real internal punctuation (followed by subsequent words) is preserved intact.
            string streamingText = StripTentativeTrailingPeriod(text);
            delta = _stabilizer.Update(streamingText, _isCjk);
        }

        string pending = shouldFlushBuffer ? string.Empty : _stabilizer.PendingHypothesis;
        if (shouldFlushBuffer)
        {
            _stabilizer.Reset();
            _slidingBuffer.Clear();
            _hasSpeechInBuffer = false;
            _transcribedDuringCurrentSilence = false;
        }

        return new AsrUpdateEvent(_channelId, delta, pending, DetectLanguageHint(text, _expectedLang), realSilenceEndpoint);
    }

    private static string StripTentativeTrailingPeriod(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return string.Empty;
        string t = text.TrimEnd();
        if (t.Length > 0 && t[^1] is '.' or '。')
            return t[..^1];
        return t;
    }

    public AsrUpdateEvent Flush()
    {
        string delta = _stabilizer.Flush();
        _stabilizer.Reset();
        _slidingBuffer.Clear();
        _hasSpeechInBuffer = false;
        _transcribedDuringCurrentSilence = false;
        return new AsrUpdateEvent(_channelId, delta, "", _expectedLang, true);
    }

    public void Reset()
    {
        _stabilizer.Reset();
        _slidingBuffer.Clear();
        _hasSpeechInBuffer = false;
        _transcribedDuringCurrentSilence = false;
    }

    private static byte[] EncodePcm16Wav(List<float> samples, int sampleRate)
    {
        int dataBytes = samples.Count * 2;
        using var ms = new MemoryStream(44 + dataBytes);
        using var bw = new BinaryWriter(ms);
        bw.Write("RIFF"u8);
        bw.Write(36 + dataBytes);
        bw.Write("WAVE"u8);
        bw.Write("fmt "u8);
        bw.Write(16);
        bw.Write((short)1); // PCM
        bw.Write((short)1); // Mono
        bw.Write(sampleRate);
        bw.Write(sampleRate * 2);
        bw.Write((short)2);
        bw.Write((short)16);
        bw.Write("data"u8);
        bw.Write(dataBytes);
        for (int i = 0; i < samples.Count; i++)
        {
            short s = (short)Math.Clamp(samples[i] * 32767f, -32768f, 32767f);
            bw.Write(s);
        }
        return ms.ToArray();
    }

    private static string DetectLanguageHint(string text, string fallback)
    {
        string normFallback = SupportedLanguages.Normalize(fallback, "ja");
        if (string.IsNullOrWhiteSpace(text)) return normFallback;

        int kanaChars = 0;
        int hangulChars = 0;
        int hanChars = 0;
        int latinChars = 0;
        foreach (char c in text)
        {
            if (c is >= '\u3040' and <= '\u30FF')
                kanaChars++;
            else if (c is (>= '\uAC00' and <= '\uD7AF') or (>= '\u1100' and <= '\u11FF') or (>= '\u3130' and <= '\u318F'))
                hangulChars++;
            else if (c is >= '\u4E00' and <= '\u9FFF')
                hanChars++;
            else if (c is (>= 'a' and <= 'z') or (>= 'A' and <= 'Z'))
                latinChars++;
        }

        if (hangulChars > 0) return "ko";
        if (kanaChars > 0) return "ja";
        if (hanChars > 0) return normFallback == "ja" ? "ja" : "zh";
        if (latinChars > 0) return "en";
        return normFallback;
    }

    public void Dispose()
    {
        // Shared SpeechCppServerHost is disposed by SimuloxSessionOrchestrator
    }
}
