using System.Runtime.InteropServices;
using System.Text.Json;

namespace Simulox.Core.Tts;

public sealed record WordTiming(string Word, double StartMs, double EndMs);

public sealed record TtsSynthesisChunk(
    float[] PcmSamples,
    int SampleRate,
    IReadOnlyList<WordTiming> WordTimings,
    bool IsFinal);

public sealed record VoiceProfileInfo(
    string Id,
    string Name,
    string Language,
    string EmbeddingPath,
    DateTimeOffset CreatedAt,
    string WavPath = "",
    string Transcript = "");

public interface INeuTtsEngine : IDisposable
{
    int SampleRate { get; }
    bool IsNativeLoaded { get; }
    IAsyncEnumerable<TtsSynthesisChunk> SynthesizeStreamAsync(
        string text,
        string languageCode,
        string? voiceProfilePath,
        CancellationToken ct = default);
    byte[] EncodeVoiceReference(ReadOnlySpan<float> pcm, int sampleRate);
}

[StructLayout(LayoutKind.Sequential)]
internal struct NeuttsOptions
{
    public int NThreads;
    public nint DataDir;
    public int NeuralEngine;
    public int Telemetry;
    public int Reserved0;
    public int Reserved1;
    public int Reserved2;
    public int Reserved3;
}

/// <summary>
/// Official neuphonic/neutts C ABI (`neutts.h`) P/Invoke engine for NeuTTS Mini 1 (Q8_0 GGUF).
/// Supports native 24kHz synthesis, exact word timings (`neutts_audio_word`), and `.mtv` voice profiles.
/// </summary>
public sealed unsafe class NeuTtsEngine : INeuTtsEngine
{
    private readonly nint _libHandle;
    private readonly nint _modelHandle;
    private readonly string _modelDir;
    private readonly object _synthLock = new();
    private nint _cachedVoiceHandle;
    private string _cachedVoicePath = "";

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate NeuttsOptions OptionsDefaultDel();
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int ModelOpenDel(nint backbone, nint decoder, ref NeuttsOptions opts, out nint outModel);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void ModelCloseDel(nint model);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int VoiceOpenDel(nint model, nint voicePath, nint transcript, nint lang, out nint outVoice);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void VoiceCloseDel(nint voice);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int SynthesizeDel(nint model, nint voice, nint text, nint lang, ulong seed, out nint outAudio);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate float* AudioSamplesDel(nint audio, out nuint nSamples);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int AudioWordCountDel(nint audio);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int AudioWordDel(nint audio, int index, out nint outText, out double startS, out double endS);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void AudioFreeDel(nint audio);
    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate nint LastErrorDel();

    private readonly ModelCloseDel? _modelClose;
    private readonly VoiceOpenDel? _voiceOpen;
    private readonly VoiceCloseDel? _voiceClose;
    private readonly SynthesizeDel? _synthesize;
    private readonly AudioSamplesDel? _audioSamples;
    private readonly AudioWordCountDel? _audioWordCount;
    private readonly AudioWordDel? _audioWord;
    private readonly AudioFreeDel? _audioFree;
    private readonly LastErrorDel? _lastError;

    public int SampleRate => 24000;
    public bool IsNativeLoaded => _modelHandle != nint.Zero;
    public string? LoadDiagnostic { get; }

    public static string? FindNeuttsDll(string? configuredDll, string? modelDir)
    {
        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        string[] dirs = [
            Path.GetDirectoryName(configuredDll ?? "") ?? "",
            AppContext.BaseDirectory,
            modelDir ?? "",
            Path.Combine(localAppData, "Simulox", "neutts"),
            Path.Combine(localAppData, "Simulox", "models", "neutts-mini-1-q8")
        ];
        if (!string.IsNullOrWhiteSpace(configuredDll) && File.Exists(configuredDll))
            return configuredDll;

        foreach (string d in dirs)
        {
            if (string.IsNullOrWhiteSpace(d) || !Directory.Exists(d)) continue;
            foreach (string name in new[] { "neutts.dll", "libneutts.dll" })
            {
                string p = Path.Combine(d, name);
                if (File.Exists(p)) return p;
            }
        }
        return null;
    }

    public NeuTtsEngine(string? dllPath, string? modelPath, int numThreads)
    {
        _modelDir = !string.IsNullOrWhiteSpace(modelPath) && File.Exists(modelPath)
            ? (Path.GetDirectoryName(modelPath) ?? "")
            : (modelPath ?? "");

        string? resolvedDll = FindNeuttsDll(dllPath, _modelDir);
        if (resolvedDll is null)
        {
            LoadDiagnostic = "neutts.dll が見つかりません（neuphonic/neutts の runtime を -DNEUTTS_SHARED=ON でビルドし配置してください）。";
            return;
        }

        if (!NativeLibrary.TryLoad(resolvedDll, out _libHandle))
        {
            LoadDiagnostic = $"neutts.dll の読み込みに失敗しました: {resolvedDll}";
            return;
        }

        if (!TryBind(out OptionsDefaultDel? optsDef, "neutts_options_default")
            || !TryBind(out ModelOpenDel? modelOpen, "neutts_model_open")
            || !TryBind(out _modelClose, "neutts_model_close")
            || !TryBind(out _voiceOpen, "neutts_voice_open")
            || !TryBind(out _voiceClose, "neutts_voice_close")
            || !TryBind(out _synthesize, "neutts_synthesize")
            || !TryBind(out _audioSamples, "neutts_audio_samples")
            || !TryBind(out _audioWordCount, "neutts_audio_word_count")
            || !TryBind(out _audioWord, "neutts_audio_word")
            || !TryBind(out _audioFree, "neutts_audio_free"))
        {
            LoadDiagnostic = "neutts.dll のシンボル解決に失敗しました。";
            return;
        }
        TryBind(out _lastError, "neutts_last_error");

        string backbone = Path.Combine(_modelDir, "neutts-backbone-q8_0.gguf");
        string decoder = Path.Combine(_modelDir, "neutts-decoder-q8_0.gguf");
        if (!File.Exists(backbone) || !File.Exists(decoder))
        {
            LoadDiagnostic = $"NeuTTS モデルファイル（neutts-backbone-q8_0.gguf / neutts-decoder-q8_0.gguf）が {_modelDir} に見つかりません。";
            return;
        }

        var opts = optsDef!();
        opts.NThreads = Math.Max(1, numThreads);
        opts.Telemetry = 0;

        nint bPtr = Marshal.StringToCoTaskMemUTF8(backbone);
        nint dPtr = Marshal.StringToCoTaskMemUTF8(decoder);
        try
        {
            int rc = modelOpen!(bPtr, dPtr, ref opts, out _modelHandle);
            if (rc != 0 || _modelHandle == nint.Zero)
            {
                string err = _lastError is not null ? (Marshal.PtrToStringUTF8(_lastError()) ?? $"rc={rc}") : $"rc={rc}";
                LoadDiagnostic = $"neutts_model_open 失敗: {err}";
                _modelHandle = nint.Zero;
            }
        }
        finally
        {
            Marshal.FreeCoTaskMem(bPtr);
            Marshal.FreeCoTaskMem(dPtr);
        }
    }

    private bool TryBind<T>(out T? fn, string exportName) where T : Delegate
    {
        if (NativeLibrary.TryGetExport(_libHandle, exportName, out var ptr))
        {
            fn = Marshal.GetDelegateForFunctionPointer<T>(ptr);
            return true;
        }
        fn = null;
        return false;
    }

    public async IAsyncEnumerable<TtsSynthesisChunk> SynthesizeStreamAsync(
        string text,
        string languageCode,
        string? voiceProfilePath,
        [System.Runtime.CompilerServices.EnumeratorCancellation] CancellationToken ct = default)
    {
        if (string.IsNullOrWhiteSpace(text) || !IsNativeLoaded)
            yield break;

        var chunk = await Task.Run(() => SynthesizeNative(text, languageCode, voiceProfilePath), ct);
        if (chunk is not null)
            yield return chunk;
    }

    private TtsSynthesisChunk? SynthesizeNative(string text, string languageCode, string? voiceProfilePath)
    {
        lock (_synthLock)
        {
            string resolvedVoice = ResolveMtvVoiceFile(voiceProfilePath);
            if (string.IsNullOrEmpty(resolvedVoice))
                return null;

            if (_cachedVoiceHandle == nint.Zero || !_cachedVoicePath.Equals(resolvedVoice, StringComparison.OrdinalIgnoreCase))
            {
                if (_cachedVoiceHandle != nint.Zero)
                {
                    _voiceClose!(_cachedVoiceHandle);
                    _cachedVoiceHandle = nint.Zero;
                }

                nint vp = Marshal.StringToCoTaskMemUTF8(resolvedVoice);
                nint tp = Marshal.StringToCoTaskMemUTF8("");
                nint lp = Marshal.StringToCoTaskMemUTF8(languageCode);
                try
                {
                    if (_voiceOpen!(_modelHandle, vp, tp, lp, out _cachedVoiceHandle) == 0)
                        _cachedVoicePath = resolvedVoice;
                }
                finally
                {
                    Marshal.FreeCoTaskMem(vp);
                    Marshal.FreeCoTaskMem(tp);
                    Marshal.FreeCoTaskMem(lp);
                }
            }

            if (_cachedVoiceHandle == nint.Zero)
                return null;

            nint textPtr = Marshal.StringToCoTaskMemUTF8(text);
            nint langPtr = Marshal.StringToCoTaskMemUTF8(languageCode);
            try
            {
                if (_synthesize!(_modelHandle, _cachedVoiceHandle, textPtr, langPtr, 42UL, out nint audioHandle) != 0 || audioHandle == nint.Zero)
                    return null;

                try
                {
                    float* ptr = _audioSamples!(audioHandle, out nuint nSamples);
                    var pcm = new float[(int)nSamples];
                    if (ptr != null && nSamples > 0)
                        new ReadOnlySpan<float>(ptr, (int)nSamples).CopyTo(pcm);

                    int wc = _audioWordCount!(audioHandle);
                    var timings = new List<WordTiming>(Math.Max(1, wc));
                    for (int i = 0; i < wc; i++)
                    {
                        if (_audioWord!(audioHandle, i, out nint wPtr, out double s, out double e) == 0)
                        {
                            string w = Marshal.PtrToStringUTF8(wPtr) ?? "";
                            timings.Add(new WordTiming(w, s * 1000.0, e * 1000.0));
                        }
                    }
                    if (timings.Count == 0)
                        timings.Add(new WordTiming(text, 0, pcm.Length * 1000.0 / SampleRate));

                    return new TtsSynthesisChunk(pcm, SampleRate, timings, IsFinal: true);
                }
                finally
                {
                    _audioFree!(audioHandle);
                }
            }
            finally
            {
                Marshal.FreeCoTaskMem(textPtr);
                Marshal.FreeCoTaskMem(langPtr);
            }
        }
    }

    private string ResolveMtvVoiceFile(string? requested)
    {
        if (!string.IsNullOrWhiteSpace(requested) && File.Exists(requested) && requested.EndsWith(".mtv", StringComparison.OrdinalIgnoreCase))
            return requested;
        if (Directory.Exists(_modelDir))
        {
            var mtv = Directory.GetFiles(_modelDir, "*.mtv", SearchOption.AllDirectories).FirstOrDefault();
            if (mtv is not null) return mtv;
        }
        return "";
    }

    public byte[] EncodeVoiceReference(ReadOnlySpan<float> pcm, int sampleRate)
    {
        using var ms = new MemoryStream();
        using var bw = new BinaryWriter(ms);
        bw.Write("NEUTTSV1"u8.ToArray());
        bw.Write(sampleRate);
        bw.Write(pcm.Length);
        return ms.ToArray();
    }

    public void Dispose()
    {
        lock (_synthLock)
        {
            if (_cachedVoiceHandle != nint.Zero)
            {
                _voiceClose?.Invoke(_cachedVoiceHandle);
                _cachedVoiceHandle = nint.Zero;
            }
            if (_modelHandle != nint.Zero)
                _modelClose?.Invoke(_modelHandle);
            if (_libHandle != nint.Zero)
                NativeLibrary.Free(_libHandle);
        }
    }
}

/// <summary>
/// Manages pre-registered speaker voice profiles (stores both clean WAV for Qwen3-TTS zero-shot
/// cloning and optional `.mtv` / embedding file for NeuTTS Mini 1).
/// </summary>
public sealed class VoiceProfileStore
{
    private readonly string _rootDir;
    private readonly string _indexPath;
    private readonly List<VoiceProfileInfo> _profiles = [];

    public IReadOnlyList<VoiceProfileInfo> Profiles => _profiles;

    public VoiceProfileStore(string rootDir)
    {
        _rootDir = rootDir;
        _indexPath = Path.Combine(rootDir, "profiles.json");
        Directory.CreateDirectory(rootDir);
        Load();
    }

    public VoiceProfileInfo RegisterProfile(string name, string language, byte[] embeddingBytes, string? sourceWavPath = null, string transcript = "")
    {
        string id = Guid.NewGuid().ToString("N")[..12];
        string embPath = Path.Combine(_rootDir, $"{id}.neutts-voice");
        File.WriteAllBytes(embPath, embeddingBytes);

        string storedWav = "";
        if (!string.IsNullOrWhiteSpace(sourceWavPath) && File.Exists(sourceWavPath))
        {
            storedWav = Path.Combine(_rootDir, $"{id}.wav");
            File.Copy(sourceWavPath, storedWav, overwrite: true);
        }

        var info = new VoiceProfileInfo(id, name.Trim(), language, embPath, DateTimeOffset.UtcNow, storedWav, transcript);
        _profiles.Add(info);
        Save();
        return info;
    }

    public bool DeleteProfile(string id)
    {
        var idx = _profiles.FindIndex(p => p.Id == id);
        if (idx < 0) return false;
        var p = _profiles[idx];
        if (File.Exists(p.EmbeddingPath)) File.Delete(p.EmbeddingPath);
        if (!string.IsNullOrEmpty(p.WavPath) && File.Exists(p.WavPath)) File.Delete(p.WavPath);
        _profiles.RemoveAt(idx);
        Save();
        return true;
    }

    private void Load()
    {
        if (!File.Exists(_indexPath)) return;
        try
        {
            var items = JsonSerializer.Deserialize<List<VoiceProfileInfo>>(File.ReadAllText(_indexPath));
            if (items is not null) _profiles.AddRange(items);
        }
        catch { }
    }

    private void Save() =>
        File.WriteAllText(_indexPath, JsonSerializer.Serialize(_profiles, new JsonSerializerOptions { WriteIndented = true }));
}

public sealed class WordTimingSynchronizer
{
    public static int FindActiveWordIndex(IReadOnlyList<WordTiming> timings, double playbackMs)
    {
        if (timings.Count == 0 || playbackMs < 0)
            return -1;

        for (int i = 0; i < timings.Count; i++)
        {
            if (playbackMs >= timings[i].StartMs && playbackMs <= timings[i].EndMs)
                return i;
            if (playbackMs < timings[i].StartMs)
                return Math.Max(0, i - 1);
        }
        return timings.Count - 1;
    }
}
