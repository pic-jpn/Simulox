using System.Diagnostics;
using System.Threading.Channels;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using NAudio.Wave.SampleProviders;
using Simulox.Core.Asr;
using Simulox.Core.Config;
using Simulox.Core.Llm;
using Simulox.Core.Tts;

namespace Simulox.Core.Audio;

public sealed record SessionStatusEvent(bool IsRunning, string Message, bool AecActive, bool TtsNativeLoaded);

/// <summary>
/// Full live audio + ASR + Text KV LLM + TTS + Word-Timing playback orchestrator.
/// Supports both Online Meeting (2ch) and Face-to-Face (1ch with AEC3) modes.
/// </summary>
#pragma warning disable CS0618 // NAudio 3.x marks WasapiCapture/WasapiLoopbackCapture/WasapiOut obsolete; keep existing stable pipeline until migrated to WasapiRecorderBuilder/WasapiPlayerBuilder
public sealed class SimuloxSessionOrchestrator : IDisposable
{
    private readonly SimuloxConfig _config;
    private readonly VoiceProfileStore _voiceStore;

    private DuplexKvSession? _kvSession;
    private SimultaneousTranslator? _translator;
    private SpeechCppServerHost? _speechAsrHost;
    private SpeechCppServerHost? _speechTtsHost;
    private IStreamingAsr? _asrCh0;
    private IStreamingAsr? _asrCh1;
    private INeuTtsEngine? _tts;
    private WebRtcAec3Processor? _aec;

    private WasapiCapture? _micCapture;
    private WasapiRecorder? _loopbackRecorder;
    private WasapiOut? _outCh0;
    private WasapiOut? _outCh1;
    private BufferedWaveProvider? _ttsBufCh0;
    private BufferedWaveProvider? _ttsBufCh1;
    private BufferedWaveProvider? _origLoopbackBuf;
    private DuckingMixer? _duckingMixer;

    private CancellationTokenSource? _cts;
    private Task? _maintenanceTask;
    private readonly Stopwatch _clock = Stopwatch.StartNew();

    private readonly record struct AsrWorkItem(float[]? Pcm16k, int SilenceMs, bool IsSilenceFlush);
    private readonly record struct LlmWorkItem(int SeqId, string CommittedDelta, int SilenceMs, bool IsFlush, long EnqueuedClockMs);
    private readonly record struct HighlightJob(int SeqId, IReadOnlyList<WordTiming> Timings, long StartClockMs, double DurationMs);

    // Per-channel adaptive noise gate, silence tracking (ms) & 320ms ASR chunk accumulation @ 16kHz
    private readonly AdaptiveSpeechNoiseGate[] _noiseGates = [new(), new()];
    private readonly List<float>[] _asrAccum = [[], []];
    private readonly int[] _silenceMs = [0, 0];
    private readonly long[] _lastSpeechClockMs = [0, 0];
    private readonly bool[] _needsSilenceFlush = [false, false];
    private readonly bool[] _silenceFlushQueued = [false, false];
    private readonly object[] _asrLocks = [new(), new()];
    private Channel<AsrWorkItem>[] _asrQueues =
    [
        Channel.CreateUnbounded<AsrWorkItem>(new UnboundedChannelOptions { SingleReader = true }),
        Channel.CreateUnbounded<AsrWorkItem>(new UnboundedChannelOptions { SingleReader = true })
    ];
    private Channel<LlmWorkItem> _llmQueue =
        Channel.CreateUnbounded<LlmWorkItem>(new UnboundedChannelOptions { SingleReader = true });
    private Channel<TranslationChunkEvent>[] _ttsQueues =
    [
        Channel.CreateUnbounded<TranslationChunkEvent>(new UnboundedChannelOptions { SingleReader = true }),
        Channel.CreateUnbounded<TranslationChunkEvent>(new UnboundedChannelOptions { SingleReader = true })
    ];
    private Channel<HighlightJob>[] _highlightQueues =
    [
        Channel.CreateUnbounded<HighlightJob>(new UnboundedChannelOptions { SingleReader = true }),
        Channel.CreateUnbounded<HighlightJob>(new UnboundedChannelOptions { SingleReader = true })
    ];
    private Task? _asrWorker0;
    private Task? _asrWorker1;
    private Task? _llmWorker;
    private Task? _ttsWorker0;
    private Task? _ttsWorker1;
    private Task? _highlightWorker0;
    private Task? _highlightWorker1;
    private long _speakerTtsMuteUntilMs;
    private bool _sameDeviceLoopbackAndHeadphone;
    private bool _sameDeviceVmicAndHeadphone;

    public bool IsRunning { get; private set; }

    public event Action<SessionStatusEvent>? OnStatusChanged;
    public event Action<int, float>? OnAudioLevel;
    public event Action<int, ProbeResult>? OnProbe;
    public event Action<AsrUpdateEvent>? OnAsrUpdate;
    public event Action<TranslationChunkEvent, IReadOnlyList<WordTiming>>? OnTranslationReady;
    public event Action<WhiteboardSnapshot>? OnWhiteboardUpdated;
    public event Action<int, int>? OnWordHighlight;
    public event Action<string>? OnError;

    public SimuloxSessionOrchestrator(SimuloxConfig config, VoiceProfileStore voiceStore)
    {
        _config = config;
        _voiceStore = voiceStore;
    }

    public void Start()
    {
        if (IsRunning) return;

        try
        {
            _cts = new CancellationTokenSource();

            // Enforce fixed single-stack profile: Nemotron 3.5 ASR + Gemma 4 E4B + Qwen3-TTS 0.6B (JA <-> EN)
            _config.NormalizeFixedProfile();

            // 1. Initialize LLM (Gemma 4 E4B via duplex.cpp Text KV)
            if (string.IsNullOrWhiteSpace(_config.Models.LlmModelPath) || !File.Exists(_config.Models.LlmModelPath))
            {
                OnError?.Invoke("Gemma 4 E4B GGUF model is not configured or not found. Open Settings -> Models to download or select it (audio waveform monitor only).");
            }
            else
            {
                _kvSession = new DuplexKvSession(_config);
                _translator = new SimultaneousTranslator(_kvSession, _config);
                _translator.OnProbeEvaluated += (seqId, p) => OnProbe?.Invoke(seqId, p);
                _translator.OnWhiteboardUpdated += wb => OnWhiteboardUpdated?.Invoke(wb);
            }

            // 2. Initialize ASR fixed to Nemotron 3.5 ASR Streaming 0.6B on dedicated speech.exe process (port 17861)
            // Use GPU (auto) when GPU offload is enabled so continuous speech stays far faster than real-time.
            string asrDevice = _config.GpuLayers > 0 ? "auto" : "cpu";
            string asrPath = _config.Models.AsrModelDir?.Trim() ?? "";
            string asrSpecOrPath = ResolveGgufAsrFile(asrPath) ?? "nemotron-3.5-asr-streaming-0.6b";
            _speechAsrHost = new SpeechCppServerHost(
                asrModelSpecOrPath: asrSpecOrPath,
                numThreads: _config.Threads.AsrThreads,
                port: 17861,
                device: asrDevice,
                warmup: true);
            _asrCh0 = new SpeechCppGgufAsrEngine(0, _speechAsrHost, _config.MyLanguage);
            if (_config.RoutingMode == RoutingMode.OnlineMeeting2Ch)
                _asrCh1 = new SpeechCppGgufAsrEngine(1, _speechAsrHost, _config.PartnerLanguage);

            // 3. Initialize TTS fixed to Qwen3-TTS 0.6B on dedicated speech.exe process (port 17862)
            string ttsDevice = _config.GpuLayers > 0 ? "auto" : "cpu";
            string ttsSpecOrPath = ResolveQwen3TtsModelSpec(_config.Models.NeuTtsModelPath);
            _speechTtsHost = new SpeechCppServerHost(
                asrModelSpecOrPath: null,
                numThreads: _config.Threads.TtsThreads,
                port: 17862,
                ttsModelSpec: ttsSpecOrPath,
                device: ttsDevice,
                warmup: true);
            _tts = new SpeechCppQwen3TtsEngine(_speechTtsHost);

            // 4. Initialize WebRTC AEC3 shim (for 1ch Face-to-Face mode)
            string aecDll = !string.IsNullOrWhiteSpace(_config.Models.WebRtcAec3DllPath)
                ? _config.Models.WebRtcAec3DllPath
                : Path.Combine(AppContext.BaseDirectory, "webrtc_aec3_shim.dll");
            if (_config.Audio.EnableWebRtcAec3)
                _aec = new WebRtcAec3Processor(aecDll, 16000);

            // 5. Reset per-session FIFO queues and open WASAPI audio capture & playback devices
            _asrQueues =
            [
                Channel.CreateUnbounded<AsrWorkItem>(new UnboundedChannelOptions { SingleReader = true }),
                Channel.CreateUnbounded<AsrWorkItem>(new UnboundedChannelOptions { SingleReader = true })
            ];
            _llmQueue = Channel.CreateUnbounded<LlmWorkItem>(new UnboundedChannelOptions { SingleReader = true });
            _ttsQueues =
            [
                Channel.CreateUnbounded<TranslationChunkEvent>(new UnboundedChannelOptions { SingleReader = true }),
                Channel.CreateUnbounded<TranslationChunkEvent>(new UnboundedChannelOptions { SingleReader = true })
            ];
            _highlightQueues =
            [
                Channel.CreateUnbounded<HighlightJob>(new UnboundedChannelOptions { SingleReader = true }),
                Channel.CreateUnbounded<HighlightJob>(new UnboundedChannelOptions { SingleReader = true })
            ];
            for (int ch = 0; ch < 2; ch++)
            {
                _noiseGates[ch].Reset();
                lock (_asrLocks[ch]) _asrAccum[ch].Clear();
                _silenceMs[ch] = 0;
                _lastSpeechClockMs[ch] = 0;
                _needsSilenceFlush[ch] = false;
                _silenceFlushQueued[ch] = false;
            }

            SetupAudioPipeline();

            IsRunning = true;
            _asrWorker0 = Task.Run(() => AsrWorkerLoopAsync(0, _cts.Token));
            _asrWorker1 = Task.Run(() => AsrWorkerLoopAsync(1, _cts.Token));
            _llmWorker = Task.Run(() => LlmWorkerLoopAsync(_cts.Token));
            _maintenanceTask = Task.Run(() => MaintenanceLoopAsync(_cts.Token));
            _ttsWorker0 = Task.Run(() => TtsPlaybackLoopAsync(0, _cts.Token));
            _ttsWorker1 = Task.Run(() => TtsPlaybackLoopAsync(1, _cts.Token));
            _highlightWorker0 = Task.Run(() => HighlightLoopAsync(0, _cts.Token));
            _highlightWorker1 = Task.Run(() => HighlightLoopAsync(1, _cts.Token));

            string modeLabel = _translator is null
                ? "Audio Monitor (Models not configured)"
                : (_config.RoutingMode == RoutingMode.OnlineMeeting2Ch ? "Online Meeting (2ch) Live" : "Face-to-Face (1ch · AEC3) Live");
            OnStatusChanged?.Invoke(new SessionStatusEvent(true, modeLabel, _aec?.IsNativeActive ?? false, _tts.IsNativeLoaded));
        }
        catch (Exception ex)
        {
            Stop();
            OnError?.Invoke($"Session start error: {ex.Message}");
        }
    }

    public void Stop()
    {
        if (!IsRunning && _cts is null) return;
        IsRunning = false;

        try { _cts?.Cancel(); } catch { }
        try { _micCapture?.StopRecording(); } catch { }
        try { _loopbackRecorder?.StopRecording(); } catch { }
        try { _outCh0?.Stop(); } catch { }
        try { _outCh1?.Stop(); } catch { }

        _micCapture?.Dispose(); _micCapture = null;
        _loopbackRecorder?.Dispose(); _loopbackRecorder = null;
        _outCh0?.Dispose(); _outCh0 = null;
        _outCh1?.Dispose(); _outCh1 = null;
        _asrCh0?.Dispose(); _asrCh0 = null;
        _asrCh1?.Dispose(); _asrCh1 = null;
        _speechAsrHost?.Dispose(); _speechAsrHost = null;
        _speechTtsHost?.Dispose(); _speechTtsHost = null;
        _tts?.Dispose(); _tts = null;
        _aec?.Dispose(); _aec = null;
        _kvSession?.Dispose(); _kvSession = null;
        _translator = null;
        _cts?.Dispose(); _cts = null;

        OnStatusChanged?.Invoke(new SessionStatusEvent(false, "Stopped", false, false));
    }

    public void SetDuckingPercent(int percent) =>
        _duckingMixer?.SetOriginalDuckingPercent(percent);

    public void UpdateLlmThreads(int nThreads, int nThreadsBatch) =>
        _kvSession?.SetThreads(nThreads, nThreadsBatch);

    private void SetupAudioPipeline()
    {
        using var enumerator = new MMDeviceEnumerator();
        var ttsWaveFmt = WaveFormat.CreateIeeeFloatWaveFormat(_tts!.SampleRate, 1);

        // Ch0 Mic Capture
        var micDev = FindDevice(enumerator, DataFlow.Capture, _config.Audio.MicDeviceId);
        if (micDev is null)
        {
            OnError?.Invoke("No microphone device found. Select a microphone in Settings -> Audio.");
        }
        else
        {
            _micCapture = new WasapiCapture(micDev);
            _micCapture.DataAvailable += (_, e) => OnCaptureBytes(0, e.Buffer, e.BytesRecorded, _micCapture.WaveFormat);
            _micCapture.RecordingStopped += (_, e) => { if (e.Exception is not null) OnError?.Invoke($"Microphone capture error: {e.Exception.Message}"); };
            _micCapture.StartRecording();
        }

        // Ch1 Headphone / Speaker Output
        var spkDev = FindDevice(enumerator, DataFlow.Render, _config.Audio.HeadphoneOutputDeviceId);
        var loopDev = _config.RoutingMode == RoutingMode.OnlineMeeting2Ch
            ? FindDevice(enumerator, DataFlow.Render, _config.Audio.LoopbackDeviceId)
            : null;
        var vmicDev = _config.RoutingMode == RoutingMode.OnlineMeeting2Ch
            ? FindDevice(enumerator, DataFlow.Render, _config.Audio.VirtualMicOutputDeviceId)
            : null;

        _sameDeviceLoopbackAndHeadphone = spkDev is not null && loopDev is not null && spkDev.ID == loopDev.ID;
        _sameDeviceVmicAndHeadphone = spkDev is not null && (vmicDev is null || spkDev.ID == vmicDev.ID);

        if (spkDev is not null)
        {
            _ttsBufCh1 = new BufferedWaveProvider(ttsWaveFmt, TimeSpan.FromSeconds(30))
            {
                DiscardOnBufferOverflow = true
            };
            ISampleProvider ch1Provider = _ttsBufCh1.ToSampleProvider();

            // Only re-inject ducked original loopback audio when loopback & headphone are DIFFERENT devices;
            // re-injecting into the same device causes a feedback loop because Windows already plays it there.
            if (_config.RoutingMode == RoutingMode.OnlineMeeting2Ch && !_sameDeviceLoopbackAndHeadphone)
            {
                _origLoopbackBuf = new BufferedWaveProvider(ttsWaveFmt) { DiscardOnBufferOverflow = true };
                _duckingMixer = new DuckingMixer(ch1Provider, _origLoopbackBuf.ToSampleProvider(), _config.Audio.OriginalAudioDuckingPercent);
                ch1Provider = _duckingMixer;
            }

            _outCh1 = new WasapiOut(spkDev, AudioClientShareMode.Shared, useEventSync: true, latency: 40);
            _outCh1.Init(ch1Provider.ToStereo());
            _outCh1.Play();
        }

        if (_config.RoutingMode == RoutingMode.OnlineMeeting2Ch)
        {
            if (loopDev is not null)
            {
                if (_sameDeviceLoopbackAndHeadphone && OperatingSystem.IsWindowsVersionAtLeast(10, 0, 19041))
                {
                    try
                    {
                        // Exclude Simulox's own TTS audio at the Windows audio engine level (Win10 2004+)
                        // so TTS playback on the same speaker/headphone never mixes into incoming speech.
                        _loopbackRecorder = new WasapiRecorderBuilder()
                            .WithProcessLoopback((uint)Environment.ProcessId, ProcessLoopbackMode.ExcludeTargetProcessTree)
                            .WithFormat(WaveFormat.CreateIeeeFloatWaveFormat(16000, 1))
                            .BuildAsync()
                            .GetAwaiter()
                            .GetResult();
                    }
                    catch
                    {
                        _loopbackRecorder = new WasapiRecorderBuilder()
                            .WithDevice(loopDev)
                            .WithLoopbackCapture()
                            .Build();
                    }
                }
                else
                {
                    _loopbackRecorder = new WasapiRecorderBuilder()
                        .WithDevice(loopDev)
                        .WithLoopbackCapture()
                        .Build();
                }

                _loopbackRecorder.DataAvailable += (buffer, _, _, _) =>
                    OnCaptureSpan(1, buffer, _loopbackRecorder.WaveFormat);
                _loopbackRecorder.StartRecording();
            }

            if (vmicDev is not null && !_sameDeviceVmicAndHeadphone)
            {
                _ttsBufCh0 = new BufferedWaveProvider(ttsWaveFmt, TimeSpan.FromSeconds(30))
                {
                    DiscardOnBufferOverflow = true
                };
                _outCh0 = new WasapiOut(vmicDev, AudioClientShareMode.Shared, useEventSync: true, latency: 40);
                _outCh0.Init(_ttsBufCh0.ToSampleProvider().ToStereo());
                _outCh0.Play();
            }
        }
    }

    private void OnCaptureBytes(int channelId, byte[] buffer, int bytesRecorded, WaveFormat srcFmt)
    {
        if (bytesRecorded <= 0 || !IsRunning) return;
        OnCaptureSpan(channelId, buffer.AsSpan(0, bytesRecorded), srcFmt);
    }

    private void OnCaptureSpan(int channelId, ReadOnlySpan<byte> buffer, WaveFormat srcFmt)
    {
        if (buffer.IsEmpty || !IsRunning) return;

        bool ttsActiveOnSpeaker = _clock.ElapsedMilliseconds < Interlocked.Read(ref _speakerTtsMuteUntilMs);

        // Convert incoming WASAPI bytes to mono float32 @ 16kHz
        float[] pcm16k = ConvertToMono16k(buffer, srcFmt);
        if (pcm16k.Length == 0) return;

        // Feed original loopback audio into DuckingMixer (only when loopback & headphone are distinct devices)
        if (channelId == 1 && _origLoopbackBuf is not null)
        {
            var resampled = ResampleLinear(pcm16k, 16000, _tts!.SampleRate);
            var bytes = new byte[resampled.Length * 4];
            Buffer.BlockCopy(resampled, 0, bytes, 0, bytes.Length);
            _origLoopbackBuf.AddSamples(bytes, 0, bytes.Length);
        }

        // Echo cancellation / optional mute-during-TTS gate on Ch0 Mic
        // (Only mute Ch0 Mic when explicitly enabled, so continuous speech is never cut off!)
        if (channelId == 0)
        {
            if (ttsActiveOnSpeaker && _config.Audio.MuteMicDuringTtsFallback)
            {
                OnAudioLevel?.Invoke(0, 0f);
                return;
            }
            if (_config.RoutingMode == RoutingMode.FaceToFace1Ch && _aec is { IsNativeActive: true })
                _aec.ProcessMicCapture(pcm16k);
        }

        // Compute raw RMS for live waveform UI, then apply adaptive speech-band noise gate before ASR
        float sumSq = 0;
        for (int i = 0; i < pcm16k.Length; i++) sumSq += pcm16k[i] * pcm16k[i];
        float rms = MathF.Sqrt(sumSq / pcm16k.Length);
        OnAudioLevel?.Invoke(channelId, Math.Min(1.0f, rms * 4.5f));

        bool speechActive;
        if (_config.Audio.EnableNoiseGate)
        {
            var gate = _noiseGates[channelId].ProcessInPlace(pcm16k);
            speechActive = gate.IsSpeechActive;
        }
        else
        {
            speechActive = rms >= 0.008f;
        }

        int frameMs = (int)(pcm16k.Length * 1000.0 / 16000.0);
        if (!speechActive)
        {
            _silenceMs[channelId] = Math.Min(10000, _silenceMs[channelId] + frameMs);
        }
        else
        {
            _silenceMs[channelId] = 0;
            _lastSpeechClockMs[channelId] = _clock.ElapsedMilliseconds;
            _needsSilenceFlush[channelId] = true;
            _silenceFlushQueued[channelId] = false;
        }

        // Accumulate into 320ms chunks (5,120 samples @ 16kHz) and enqueue in strict FIFO order
        const int chunkSamples = 5120;
        float[]? readyChunk = null;
        lock (_asrLocks[channelId])
        {
            _asrAccum[channelId].AddRange(pcm16k);
            if (_asrAccum[channelId].Count >= chunkSamples)
            {
                readyChunk = _asrAccum[channelId].ToArray();
                _asrAccum[channelId].Clear();
            }
        }

        if (readyChunk is not null)
        {
            _asrQueues[channelId].Writer.TryWrite(new AsrWorkItem(readyChunk, _silenceMs[channelId], IsSilenceFlush: false));
        }
    }

    private async Task AsrWorkerLoopAsync(int channelId, CancellationToken ct)
    {
        var reader = _asrQueues[channelId].Reader;
        while (!ct.IsCancellationRequested)
        {
            AsrWorkItem item;
            try
            {
                item = await reader.ReadAsync(ct);
            }
            catch (OperationCanceledException) { break; }

            try
            {
                // Coalesce any backlogged audio chunks so ASR NEVER falls behind real-time
                // even during long rapid continuous speech.
                if (!item.IsSilenceFlush && reader.TryPeek(out _))
                {
                    var merged = new List<float>(item.Pcm16k?.Length ?? 0);
                    if (item.Pcm16k is { Length: > 0 })
                        merged.AddRange(item.Pcm16k);
                    int latestSilence = item.SilenceMs;
                    bool sawFlush = false;

                    while (reader.TryRead(out var next))
                    {
                        if (next.Pcm16k is { Length: > 0 })
                            merged.AddRange(next.Pcm16k);
                        latestSilence = next.SilenceMs;
                        if (next.IsSilenceFlush)
                        {
                            sawFlush = true;
                            break;
                        }
                    }

                    item = new AsrWorkItem(
                        merged.Count > 0 ? merged.ToArray() : null,
                        latestSilence,
                        sawFlush);
                }

                ProcessAsrWorkItem(channelId, item, ct);
            }
            catch (OperationCanceledException) { break; }
            catch (Exception ex)
            {
                if (IsRunning && !ct.IsCancellationRequested)
                    OnError?.Invoke($"ASR pipeline error (Ch{channelId}): {ex.Message}");
            }
        }
    }

    private void ProcessAsrWorkItem(int channelId, AsrWorkItem item, CancellationToken ct)
    {
        var asr = channelId == 0 ? _asrCh0 : _asrCh1;
        if (asr is null || !IsRunning || ct.IsCancellationRequested) return;

        AsrUpdateEvent upd;
        int effectiveSilence;
        if (item.IsSilenceFlush)
        {
            upd = item.Pcm16k is { Length: > 0 }
                ? asr.PushAudio(item.Pcm16k, currentSilenceMs: 700, ct)
                : asr.Flush();
            effectiveSilence = 700;
            _needsSilenceFlush[channelId] = false;
            _silenceFlushQueued[channelId] = false;
        }
        else
        {
            upd = asr.PushAudio(item.Pcm16k!, item.SilenceMs, ct);
            effectiveSilence = upd.IsEndpoint ? Math.Max(item.SilenceMs, 650) : item.SilenceMs;
            if (upd.IsEndpoint)
                _needsSilenceFlush[channelId] = false;
        }

        // In 2ch mode (JA <-> EN fixed), drop pure opposite-language echoes (e.g., English TTS leaking into Japanese loopback)
        string expectedLang = channelId == 0 ? _config.MyLanguage : _config.PartnerLanguage;
        if (_config.RoutingMode == RoutingMode.OnlineMeeting2Ch
            && !string.IsNullOrWhiteSpace(upd.CommittedDelta)
            && IsOppositeLanguageEchoOnly(upd.CommittedDelta, expectedLang))
        {
            if (!item.IsSilenceFlush && !upd.IsEndpoint)
                return;
            upd = upd with { CommittedDelta = "" };
        }

        if (!string.IsNullOrEmpty(upd.CommittedDelta) || !string.IsNullOrEmpty(upd.PendingHypothesis))
            OnAsrUpdate?.Invoke(upd);

        if (_translator is null) return;
        if (string.IsNullOrEmpty(upd.CommittedDelta) && !upd.IsEndpoint && !item.IsSilenceFlush)
            return;

        int targetSeqId = channelId;
        if (_config.RoutingMode == RoutingMode.FaceToFace1Ch)
            targetSeqId = upd.DetectedLanguage.Equals(_config.PartnerLanguage, StringComparison.OrdinalIgnoreCase) ? 1 : 0;

        // Hand off to the dedicated LLM worker so ASR immediately resumes listening without blocking!
        _llmQueue.Writer.TryWrite(new LlmWorkItem(
            targetSeqId,
            upd.CommittedDelta,
            effectiveSilence,
            upd.IsEndpoint || item.IsSilenceFlush,
            _clock.ElapsedMilliseconds));
    }

    private async Task LlmWorkerLoopAsync(CancellationToken ct)
    {
        var reader = _llmQueue.Reader;
        while (!ct.IsCancellationRequested)
        {
            LlmWorkItem item;
            try
            {
                item = await reader.ReadAsync(ct);
            }
            catch (OperationCanceledException) { break; }

            if (_translator is null || !IsRunning)
                continue;

            try
            {
                // Coalesce consecutive queued ASR deltas for the same channel so LLM catches up in one pass
                string delta = item.CommittedDelta;
                int silenceMs = item.SilenceMs;
                bool isFlush = item.IsFlush;
                while (reader.TryPeek(out var next) && next.SeqId == item.SeqId)
                {
                    if (!reader.TryRead(out var consumed))
                        break;
                    if (!string.IsNullOrEmpty(consumed.CommittedDelta))
                    {
                        delta = string.IsNullOrEmpty(delta)
                            ? consumed.CommittedDelta
                            : delta + consumed.CommittedDelta;
                    }
                    silenceMs = Math.Max(silenceMs, consumed.SilenceMs);
                    isFlush |= consumed.IsFlush;
                }

                long nowMs = _clock.ElapsedMilliseconds;
                var trans = _translator.FeedCommittedAsrText(item.SeqId, delta, silenceMs, nowMs, ct);
                if (trans is not null && !string.IsNullOrWhiteSpace(trans.TranslatedText))
                {
                    OnTranslationReady?.Invoke(trans, BuildInstantWordTimings(trans.TranslatedText));
                    _ttsQueues[item.SeqId].Writer.TryWrite(trans);

                    foreach (var extra in _translator.DrainReadyClauses(item.SeqId, silenceMs, nowMs, ct))
                    {
                        if (!string.IsNullOrWhiteSpace(extra.TranslatedText))
                        {
                            OnTranslationReady?.Invoke(extra, BuildInstantWordTimings(extra.TranslatedText));
                            _ttsQueues[item.SeqId].Writer.TryWrite(extra);
                        }
                    }
                }
            }
            catch (OperationCanceledException) { break; }
            catch (Exception ex)
            {
                if (IsRunning && !ct.IsCancellationRequested)
                    OnError?.Invoke($"LLM translation error (Ch{item.SeqId}): {ex.Message}");
            }
        }
    }

    private static bool IsOppositeLanguageEchoOnly(string text, string expectedLang)
    {
        int kanaChars = 0;
        int hanChars = 0;
        int hangulChars = 0;
        int enChars = 0;
        foreach (char c in text)
        {
            if (c is >= '\u3040' and <= '\u30FF')
                kanaChars++;
            else if (c is >= '\u4E00' and <= '\u9FFF')
                hanChars++;
            else if (c is (>= '\uAC00' and <= '\uD7AF') or (>= '\u1100' and <= '\u11FF') or (>= '\u3130' and <= '\u318F'))
                hangulChars++;
            else if (c is (>= 'a' and <= 'z') or (>= 'A' and <= 'Z'))
                enChars++;
        }

        string lang = SupportedLanguages.Normalize(expectedLang, "ja");
        return lang switch
        {
            "ja" => (kanaChars + hanChars) == 0 && (enChars >= 3 || hangulChars >= 2),
            "zh" => hanChars == 0 && (enChars >= 3 || kanaChars >= 2 || hangulChars >= 2),
            "ko" => hangulChars == 0 && (enChars >= 3 || kanaChars >= 2 || hanChars >= 2),
            "en" => enChars == 0 && (kanaChars + hanChars + hangulChars) >= 2,
            _ => false
        };
    }

    private async Task TtsPlaybackLoopAsync(int seqId, CancellationToken ct)
    {
        var reader = _ttsQueues[seqId].Reader;
        while (!ct.IsCancellationRequested)
        {
            try
            {
                var trans = await reader.ReadAsync(ct);
                await SynthesizeAndPlayAsync(trans, ct);
            }
            catch (OperationCanceledException) { break; }
            catch (Exception ex)
            {
                if (IsRunning && !ct.IsCancellationRequested)
                    OnError?.Invoke($"TTS playback error (Ch{seqId}): {ex.Message}");
            }
        }
    }

    private async Task SynthesizeAndPlayAsync(TranslationChunkEvent trans, CancellationToken ct)
    {
        if (_tts is null) return;

        string tgtLang = trans.SeqId == 0 ? _config.PartnerLanguage : _config.MyLanguage;
        string? voiceArg = _config.Models.TtsBackend == TtsBackendKind.Qwen3Tts
            ? SpeechCppServerHost.PickQwen3DefaultVoice(tgtLang)
            : ResolveVoiceProfilePath(trans.SeqId);

        var targetBuf = (trans.SeqId == 0 && _config.RoutingMode == RoutingMode.OnlineMeeting2Ch && _ttsBufCh0 is not null)
            ? _ttsBufCh0
            : _ttsBufCh1;

        bool playsOnSpeaker = ReferenceEquals(targetBuf, _ttsBufCh1);
        long firstChunkPlayStartMs = 0;
        double totalDurationMs = 0;

        await foreach (var chunk in _tts.SynthesizeStreamAsync(trans.TranslatedText, tgtLang, voiceArg, ct))
        {
            if (chunk.PcmSamples.Length == 0)
                continue;

            // Feed speaker reference into AEC3 when playing on shared speaker (1ch mode)
            if (_config.RoutingMode == RoutingMode.FaceToFace1Ch && _aec is { IsNativeActive: true })
            {
                var ref16k = ResampleLinear(chunk.PcmSamples, chunk.SampleRate, 16000);
                _aec.FeedSpeakerReference(ref16k);
            }

            if (firstChunkPlayStartMs == 0)
            {
                double queuedAheadMs = targetBuf?.BufferedDuration.TotalMilliseconds ?? 0;
                firstChunkPlayStartMs = _clock.ElapsedMilliseconds + (long)queuedAheadMs;
            }

            double chunkMs = chunk.PcmSamples.Length * 1000.0 / chunk.SampleRate;
            totalDurationMs += chunkMs;

            if (targetBuf is not null)
            {
                var bytes = new byte[chunk.PcmSamples.Length * 4];
                Buffer.BlockCopy(chunk.PcmSamples, 0, bytes, 0, bytes.Length);
                targetBuf.AddSamples(bytes, 0, bytes.Length);
            }

            if (playsOnSpeaker)
            {
                double bufferedMs = targetBuf?.BufferedDuration.TotalMilliseconds ?? chunkMs;
                long muteUntil = _clock.ElapsedMilliseconds + (long)bufferedMs + 400;
                long prev;
                do
                {
                    prev = Interlocked.Read(ref _speakerTtsMuteUntilMs);
                    if (muteUntil <= prev) break;
                } while (Interlocked.CompareExchange(ref _speakerTtsMuteUntilMs, muteUntil, prev) != prev);
            }
        }

        // Schedule word-timing highlight asynchronously so TTS synthesis immediately starts the next chunk!
        if (totalDurationMs > 0)
        {
            var timings = BuildProportionalWordTimings(trans.TranslatedText, totalDurationMs);
            _highlightQueues[trans.SeqId].Writer.TryWrite(
                new HighlightJob(trans.SeqId, timings, firstChunkPlayStartMs, totalDurationMs));
        }
    }

    private async Task HighlightLoopAsync(int seqId, CancellationToken ct)
    {
        var reader = _highlightQueues[seqId].Reader;
        while (!ct.IsCancellationRequested)
        {
            HighlightJob job;
            try
            {
                job = await reader.ReadAsync(ct);
            }
            catch (OperationCanceledException) { break; }

            long waitMs = job.StartClockMs - _clock.ElapsedMilliseconds;
            if (waitMs > 5)
            {
                try { await Task.Delay((int)Math.Min(waitMs, 15000), ct); }
                catch (OperationCanceledException) { break; }
            }

            int lastIdx = -1;
            while (!ct.IsCancellationRequested)
            {
                double elapsed = _clock.ElapsedMilliseconds - job.StartClockMs;
                if (elapsed >= job.DurationMs)
                    break;

                int idx = WordTimingSynchronizer.FindActiveWordIndex(job.Timings, Math.Max(0, elapsed));
                if (idx != lastIdx && idx >= 0)
                {
                    lastIdx = idx;
                    OnWordHighlight?.Invoke(job.SeqId, idx);
                }

                try { await Task.Delay(33, ct); }
                catch (OperationCanceledException) { break; }
            }
        }
    }

    private static IReadOnlyList<WordTiming> BuildProportionalWordTimings(string text, double totalMs)
    {
        var words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 0) return [new WordTiming(text, 0, totalMs)];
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

    private static IReadOnlyList<WordTiming> BuildInstantWordTimings(string text)
    {
        var words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
        if (words.Length == 0) return [new WordTiming(text, 0, 200)];
        var list = new List<WordTiming>(words.Length);
        double cursor = 0;
        foreach (var w in words)
        {
            double dur = Math.Clamp(w.Length * 60.0, 100.0, 500.0);
            list.Add(new WordTiming(w, cursor, cursor + dur));
            cursor += dur;
        }
        return list;
    }

    private string? ResolveVoiceProfilePath(int seqId)
    {
        bool useClone = seqId == 0 ? _config.Voices.UseClonedVoiceCh0 : _config.Voices.UseClonedVoiceCh1;
        if (!useClone) return null;
        string id = seqId == 0 ? _config.Voices.ClonedProfileIdCh0 : _config.Voices.ClonedProfileIdCh1;
        return _voiceStore.Profiles.FirstOrDefault(p => p.Id == id)?.EmbeddingPath;
    }

    private async Task MaintenanceLoopAsync(CancellationToken ct)
    {
        long lastCompactionMs = 0;
        while (!ct.IsCancellationRequested)
        {
            try
            {
                await Task.Delay(150, ct);
                long now = _clock.ElapsedMilliseconds;

                // Wall-clock silence flush: enqueue once onto the strict FIFO ASR queue so it always runs
                // AFTER all previously captured audio chunks (and also flushes any buffered LLM source).
                for (int ch = 0; ch < 2; ch++)
                {
                    bool hasPending = _needsSilenceFlush[ch] || (_translator?.HasPendingSource(ch) ?? false);
                    if (hasPending && !_silenceFlushQueued[ch] && _lastSpeechClockMs[ch] > 0 && (now - _lastSpeechClockMs[ch]) >= 700)
                    {
                        _needsSilenceFlush[ch] = false;
                        _silenceFlushQueued[ch] = true;
                        float[]? leftover = null;
                        lock (_asrLocks[ch])
                        {
                            if (_asrAccum[ch].Count > 0)
                            {
                                leftover = _asrAccum[ch].ToArray();
                                _asrAccum[ch].Clear();
                            }
                        }
                        _asrQueues[ch].Writer.TryWrite(new AsrWorkItem(leftover, 700, IsSilenceFlush: true));
                    }
                }

                if (_translator is not null && (now - lastCompactionMs) >= 1000)
                {
                    lastCompactionMs = now;
                    _translator.TryCompactIfIdle(0, now);
                    _translator.TryCompactIfIdle(1, now);
                }
            }
            catch (OperationCanceledException) { break; }
            catch { }
        }
    }

    private static string? ResolveGgufAsrFile(string asrPath)
    {
        if (string.IsNullOrWhiteSpace(asrPath)) return null;
        if (File.Exists(asrPath) && asrPath.EndsWith(".gguf", StringComparison.OrdinalIgnoreCase))
            return asrPath;
        if (Directory.Exists(asrPath))
        {
            var gguf = Directory.GetFiles(asrPath, "*.gguf").FirstOrDefault();
            if (gguf is not null) return gguf;
        }
        return null;
    }

    private static string ResolveQwen3TtsModelSpec(string configuredPath)
    {
        if (!string.IsNullOrWhiteSpace(configuredPath)
            && File.Exists(configuredPath)
            && new FileInfo(configuredPath).Length > 0)
        {
            return configuredPath;
        }

        string appDataModels = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Simulox",
            "models",
            "qwen3-tts-0.6b",
            "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf");
        if (File.Exists(appDataModels) && new FileInfo(appDataModels).Length > 0)
            return appDataModels;

        return "qwen3-tts-0.6b:q4_k";
    }

    private static MMDevice? FindDevice(MMDeviceEnumerator enumerator, DataFlow flow, string id)
    {
        if (!string.IsNullOrWhiteSpace(id))
        {
            try { return enumerator.GetDevice(id); } catch { }
        }
        try { return enumerator.GetDefaultAudioEndpoint(flow, Role.Communications); } catch { return null; }
    }

    private static float[] ConvertToMono16k(ReadOnlySpan<byte> buffer, WaveFormat fmt)
    {
        int channels = Math.Max(1, fmt.Channels);
        float[] mono;

        if (fmt.Encoding == WaveFormatEncoding.IeeeFloat && fmt.BitsPerSample == 32)
        {
            int frames = buffer.Length / (4 * channels);
            mono = new float[frames];
            for (int f = 0; f < frames; f++)
            {
                float sum = 0;
                for (int c = 0; c < channels; c++)
                    sum += BitConverter.ToSingle(buffer.Slice((f * channels + c) * 4, 4));
                mono[f] = sum / channels;
            }
        }
        else if (fmt.BitsPerSample == 16)
        {
            int frames = buffer.Length / (2 * channels);
            mono = new float[frames];
            for (int f = 0; f < frames; f++)
            {
                float sum = 0;
                for (int c = 0; c < channels; c++)
                    sum += BitConverter.ToInt16(buffer.Slice((f * channels + c) * 2, 2)) / 32768f;
                mono[f] = sum / channels;
            }
        }
        else
        {
            return [];
        }

        return fmt.SampleRate == 16000 ? mono : ResampleLinear(mono, fmt.SampleRate, 16000);
    }

    private static float[] ResampleLinear(float[] input, int srcRate, int dstRate)
    {
        if (input.Length == 0 || srcRate == dstRate) return input;
        double ratio = (double)dstRate / srcRate;
        int outLen = Math.Max(1, (int)(input.Length * ratio));
        var output = new float[outLen];
        for (int i = 0; i < outLen; i++)
        {
            double srcPos = i / ratio;
            int idx = (int)srcPos;
            double frac = srcPos - idx;
            float s0 = input[Math.Min(idx, input.Length - 1)];
            float s1 = input[Math.Min(idx + 1, input.Length - 1)];
            output[i] = (float)(s0 + (s1 - s0) * frac);
        }
        return output;
    }

    public void Dispose() => Stop();
}
