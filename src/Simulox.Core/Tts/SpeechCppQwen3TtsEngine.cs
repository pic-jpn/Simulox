using System.Text;
using System.Text.Json;
using NAudio.Wave;
using Simulox.Core.Asr;

namespace Simulox.Core.Tts;

/// <summary>
/// Zero-shot cross-lingual TTS engine backed by `speech.cpp` (`qwen3-tts-0.6b:q4_k`).
/// Supports all 9 Simulox languages and zero-shot voice cloning via `--add-voice <id>=<ref.wav>`.
/// </summary>
public sealed class SpeechCppQwen3TtsEngine : INeuTtsEngine
{
    private readonly SpeechCppServerHost _host;
    private readonly string _defaultVoice;
    private readonly long? _fixedSeed;

    public int SampleRate { get; private set; } = 24000;
    public bool IsNativeLoaded => true;

    public SpeechCppQwen3TtsEngine(SpeechCppServerHost host, string defaultVoice = "ono_anna", long? fixedSeed = null)
    {
        _host = host;
        _defaultVoice = defaultVoice;
        _fixedSeed = fixedSeed;
    }

    public async IAsyncEnumerable<TtsSynthesisChunk> SynthesizeStreamAsync(
        string text,
        string languageCode,
        string? voiceNameOrProfileId,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(text))
            yield break;

        string voice = string.IsNullOrWhiteSpace(voiceNameOrProfileId) ? _defaultVoice : voiceNameOrProfileId;
        bool yieldedAny = false;

        await foreach (var pcmChunk in _host.SynthesizeSpeechPcmStreamAsync(
            text,
            voice,
            languageCode,
            onSampleRateDetected: sr => SampleRate = sr,
            seed: _fixedSeed,
            ct: ct))
        {
            if (pcmChunk.Length == 0)
                continue;
            yieldedAny = true;
            yield return new TtsSynthesisChunk(pcmChunk, SampleRate, [], IsFinal: false);
        }

        if (!yieldedAny)
        {
            // Fallback to WAV endpoint if streaming PCM yielded nothing
            byte[] wavBytes = await _host.SynthesizeSpeechWavAsync(text, voice, languageCode, ct);
            if (wavBytes.Length <= 44)
                yield break;

            var (samples, sr) = DecodeWavToFloatMono(wavBytes);
            if (samples.Length == 0)
                yield break;

            SampleRate = sr;
            double totalMs = samples.Length * 1000.0 / sr;
            var timings = BuildProportionalTimings(text, totalMs);
            yield return new TtsSynthesisChunk(samples, sr, timings, IsFinal: true);
        }
    }

    public byte[] EncodeVoiceReference(ReadOnlySpan<float> pcm, int sampleRate) => [];

    private static (float[] Samples, int SampleRate) DecodeWavToFloatMono(byte[] wavBytes)
    {
        using var ms = new MemoryStream(wavBytes);
        using var reader = new WaveFileReader(ms);
        var provider = reader.ToSampleProvider();
        int sr = provider.WaveFormat.SampleRate;
        int ch = Math.Max(1, provider.WaveFormat.Channels);

        var all = new List<float>();
        var buf = new float[8192];
        int read;
        while ((read = provider.Read(buf.AsSpan())) > 0)
        {
            if (ch == 1)
            {
                for (int i = 0; i < read; i++) all.Add(buf[i]);
            }
            else
            {
                for (int i = 0; i + ch <= read; i += ch)
                {
                    float sum = 0;
                    for (int c = 0; c < ch; c++) sum += buf[i + c];
                    all.Add(sum / ch);
                }
            }
        }
        return (all.ToArray(), sr);
    }

    private static List<WordTiming> BuildProportionalTimings(string text, double totalMs)
    {
        var words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 0)
            return [new WordTiming(text, 0, totalMs)];

        int totalChars = Math.Max(1, words.Sum(w => w.Length));
        var list = new List<WordTiming>(words.Length);
        double cursor = 0;
        foreach (var w in words)
        {
            double dur = totalMs * ((double)w.Length / totalChars);
            list.Add(new WordTiming(w, cursor, cursor + dur));
            cursor += dur;
        }
        return list;
    }

    public void Dispose()
    {
        // Shared SpeechCppServerHost is disposed by SimuloxSessionOrchestrator
    }
}
