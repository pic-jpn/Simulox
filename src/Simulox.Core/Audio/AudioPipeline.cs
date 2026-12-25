using System.Runtime.InteropServices;
using NAudio.CoreAudioApi;
using NAudio.Wave;

namespace Simulox.Core.Audio;

public sealed record AudioDeviceInfo(string Id, string FriendlyName, bool IsDefault);

public sealed record AudioDeviceSnapshot(
    IReadOnlyList<AudioDeviceInfo> CaptureDevices,
    IReadOnlyList<AudioDeviceInfo> RenderDevices);

/// <summary>
/// Enumerates Windows WASAPI capture (mic) and render (headphones / speakers / VB-Cable) devices.
/// </summary>
public static class AudioDeviceCatalog
{
    public static AudioDeviceSnapshot Enumerate()
    {
        using var enumerator = new MMDeviceEnumerator();
        string defaultCaptureId = TryGetDefaultId(enumerator, DataFlow.Capture);
        string defaultRenderId = TryGetDefaultId(enumerator, DataFlow.Render);

        var captures = enumerator.EnumerateAudioEndPoints(DataFlow.Capture, DeviceState.Active)
            .Select(d => new AudioDeviceInfo(d.ID, d.FriendlyName, d.ID == defaultCaptureId))
            .ToList();

        var renders = enumerator.EnumerateAudioEndPoints(DataFlow.Render, DeviceState.Active)
            .Select(d => new AudioDeviceInfo(d.ID, d.FriendlyName, d.ID == defaultRenderId))
            .ToList();

        return new AudioDeviceSnapshot(captures, renders);
    }

    private static string TryGetDefaultId(MMDeviceEnumerator enumerator, DataFlow flow)
    {
        try { return enumerator.GetDefaultAudioEndpoint(flow, Role.Communications).ID; }
        catch { return string.Empty; }
    }
}

/// <summary>
/// Real-time sample mixer that blends translated TTS audio (100%) with original WASAPI loopback
/// audio ducked to 10-20% so listeners retain tone, prosody, and emotion.
/// </summary>
public sealed class DuckingMixer : ISampleProvider
{
    private readonly ISampleProvider _ttsProvider;
    private readonly ISampleProvider? _originalProvider;
    private volatile float _originalGain;

    public WaveFormat WaveFormat => _ttsProvider.WaveFormat;

    public DuckingMixer(ISampleProvider ttsProvider, ISampleProvider? originalProvider, int originalDuckingPercent = 15)
    {
        _ttsProvider = ttsProvider;
        _originalProvider = originalProvider;
        SetOriginalDuckingPercent(originalDuckingPercent);
    }

    public void SetOriginalDuckingPercent(int percent) =>
        _originalGain = Math.Clamp(percent, 0, 100) / 100f;

    public int Read(Span<float> buffer)
    {
        int readTts = _ttsProvider.Read(buffer);
        if (_originalProvider is null || _originalGain <= 0.001f)
            return readTts;

        var origBuf = new float[buffer.Length];
        int readOrig = _originalProvider.Read(origBuf.AsSpan());
        int n = Math.Max(readTts, readOrig);
        float gain = _originalGain;

        for (int i = 0; i < n; i++)
        {
            float tts = i < readTts ? buffer[i] : 0f;
            float orig = i < readOrig ? origBuf[i] * gain : 0f;
            buffer[i] = Math.Clamp(tts + orig, -1.0f, 1.0f);
        }
        return n;
    }

    public int Read(float[] buffer, int offset, int count) =>
        Read(buffer.AsSpan(offset, count));
}

/// <summary>
/// Native WebRTC APM (AEC3) wrapper for 1ch Face-to-Face speaker echo cancellation.
/// Processes 10ms 16kHz mono frames (160 samples). Gracefully degrades if DLL is absent.
/// </summary>
public sealed unsafe class WebRtcAec3Processor : IDisposable
{
    private readonly nint _libHandle;
    private readonly nint _aecHandle;
    public bool IsNativeActive => _aecHandle != nint.Zero;

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate nint CreateDelegate(int sampleRateHz);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate void DestroyDelegate(nint handle);

    [UnmanagedFunctionPointer(CallingConvention.Cdecl)]
    private delegate int ProcessFrameDelegate(nint handle, float* samples, int count);

    private readonly DestroyDelegate? _destroy;
    private readonly ProcessFrameDelegate? _processReverse;
    private readonly ProcessFrameDelegate? _processCapture;

    public WebRtcAec3Processor(string? dllPath, int sampleRateHz = 16000)
    {
        if (string.IsNullOrWhiteSpace(dllPath) || !File.Exists(dllPath))
            return;

        if (!NativeLibrary.TryLoad(dllPath, out _libHandle))
            return;

        if (NativeLibrary.TryGetExport(_libHandle, "simulox_aec3_create", out var createPtr)
            && NativeLibrary.TryGetExport(_libHandle, "simulox_aec3_destroy", out var destroyPtr)
            && NativeLibrary.TryGetExport(_libHandle, "simulox_aec3_process_reverse", out var revPtr)
            && NativeLibrary.TryGetExport(_libHandle, "simulox_aec3_process_capture", out var capPtr))
        {
            var create = Marshal.GetDelegateForFunctionPointer<CreateDelegate>(createPtr);
            _destroy = Marshal.GetDelegateForFunctionPointer<DestroyDelegate>(destroyPtr);
            _processReverse = Marshal.GetDelegateForFunctionPointer<ProcessFrameDelegate>(revPtr);
            _processCapture = Marshal.GetDelegateForFunctionPointer<ProcessFrameDelegate>(capPtr);
            _aecHandle = create(sampleRateHz);
        }
    }

    public void FeedSpeakerReference(ReadOnlySpan<float> renderFrame16k)
    {
        if (_aecHandle == nint.Zero || _processReverse is null || renderFrame16k.IsEmpty) return;
        fixed (float* p = renderFrame16k)
        {
            _processReverse(_aecHandle, p, renderFrame16k.Length);
        }
    }

    public void ProcessMicCapture(Span<float> micFrame16k)
    {
        if (_aecHandle == nint.Zero || _processCapture is null || micFrame16k.IsEmpty) return;
        fixed (float* p = micFrame16k)
        {
            _processCapture(_aecHandle, p, micFrame16k.Length);
        }
    }

    public void Dispose()
    {
        if (_aecHandle != nint.Zero && _destroy is not null)
            _destroy(_aecHandle);
        if (_libHandle != nint.Zero)
            NativeLibrary.Free(_libHandle);
    }
}
