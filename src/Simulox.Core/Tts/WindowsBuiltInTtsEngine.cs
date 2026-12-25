using System.Globalization;
using System.Speech.AudioFormat;
using System.Speech.Synthesis;

namespace Simulox.Core.Tts;

/// <summary>
/// Zero-download Windows built-in TTS engine using System.Speech.
/// Produces real PCM audio + real word-level AudioPosition timings for subtitle highlighting.
/// </summary>
public sealed class WindowsBuiltInTtsEngine : INeuTtsEngine
{
    public int SampleRate => 24000;
    public bool IsNativeLoaded => true;

    public async IAsyncEnumerable<TtsSynthesisChunk> SynthesizeStreamAsync(
        string text,
        string languageCode,
        string? voiceProfilePath,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(text))
            yield break;

        var chunk = await Task.Run(() => SynthesizeBlocking(text, languageCode), ct);
        yield return chunk;
    }

    private TtsSynthesisChunk SynthesizeBlocking(string text, string languageCode)
    {
        using var synth = new SpeechSynthesizer();
        using var ms = new MemoryStream();

        var fmt = new SpeechAudioFormatInfo(SampleRate, AudioBitsPerSample.Sixteen, AudioChannel.Mono);
        synth.SetOutputToAudioStream(ms, fmt);

        // Pick a matching installed voice for the target language if available
        var targetCulture = MapCulture(languageCode);
        var match = synth.GetInstalledVoices()
            .Where(v => v.Enabled && v.VoiceInfo?.Culture is not null)
            .FirstOrDefault(v => string.Equals(
                v.VoiceInfo?.Culture?.TwoLetterISOLanguageName,
                targetCulture.TwoLetterISOLanguageName,
                StringComparison.OrdinalIgnoreCase));
        if (match?.VoiceInfo?.Name is string voiceName)
            synth.SelectVoice(voiceName);

        var rawEvents = new List<(string Word, double StartMs)>();
        synth.SpeakProgress += (_, e) =>
        {
            if (!string.IsNullOrEmpty(e.Text))
                rawEvents.Add((e.Text, e.AudioPosition.TotalMilliseconds));
        };

        synth.Speak(text);

        byte[] pcm16Bytes = ms.ToArray();
        int sampleCount = pcm16Bytes.Length / 2;
        var samples = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++)
            samples[i] = BitConverter.ToInt16(pcm16Bytes, i * 2) / 32768f;

        double totalMs = sampleCount * 1000.0 / SampleRate;
        var timings = new List<WordTiming>(rawEvents.Count);
        for (int i = 0; i < rawEvents.Count; i++)
        {
            double start = rawEvents[i].StartMs;
            double end = (i + 1 < rawEvents.Count) ? rawEvents[i + 1].StartMs : totalMs;
            timings.Add(new WordTiming(rawEvents[i].Word, start, Math.Max(start + 40, end)));
        }
        if (timings.Count == 0)
            timings.Add(new WordTiming(text, 0, Math.Max(100, totalMs)));

        return new TtsSynthesisChunk(samples, SampleRate, timings, IsFinal: true);
    }

    public byte[] EncodeVoiceReference(ReadOnlySpan<float> pcm, int sampleRate) => [];

    private static CultureInfo MapCulture(string code) => code.ToLowerInvariant() switch
    {
        "ja" => new CultureInfo("ja-JP"),
        "en" => new CultureInfo("en-US"),
        "zh" => new CultureInfo("zh-CN"),
        "ko" => new CultureInfo("ko-KR"),
        "fr" => new CultureInfo("fr-FR"),
        "de" => new CultureInfo("de-DE"),
        "es" => new CultureInfo("es-ES"),
        "pt" => new CultureInfo("pt-BR"),
        "it" => new CultureInfo("it-IT"),
        _ => CultureInfo.InvariantCulture
    };

    public void Dispose() { }
}
