using SherpaOnnx;
using Simulox.Core.Config;

namespace Simulox.Core.Asr;

public sealed record AsrUpdateEvent(
    int ChannelId,
    string CommittedDelta,
    string PendingHypothesis,
    string DetectedLanguage,
    bool IsEndpoint);

public interface IStreamingAsr : IDisposable
{
    AsrUpdateEvent PushAudio(ReadOnlySpan<float> pcm16k, int currentSilenceMs = 0, CancellationToken ct = default);
    AsrUpdateEvent Flush();
    void Reset();
}

/// <summary>
/// CPU-pinned streaming ASR engine backed by sherpa-onnx.
/// Supports Nemotron/Transducer ONNX models and SenseVoiceSmall INT8 (with sliding window + LocalAgreement-2).
/// </summary>
public sealed class SherpaOnnxAsrEngine : IStreamingAsr
{
    private readonly int _channelId;
    private readonly AsrBackendKind _backend;
    private readonly LocalAgreementStabilizer _stabilizer = new();
    private readonly bool _isCjk;
    private readonly string _defaultLang;

    private OnlineRecognizer? _onlineRecognizer;
    private OnlineStream? _onlineStream;

    private OfflineRecognizer? _offlineRecognizer;
    private readonly List<float> _slidingBuffer = [];
    private bool _hasSpeechInBuffer;
    private const int SampleRate = 16000;
    private const int MaxSlidingSamples = SampleRate * 12;

    public SherpaOnnxAsrEngine(
        int channelId,
        AsrBackendKind backend,
        string modelDir,
        int numThreads,
        string expectedLang)
    {
        _channelId = channelId;
        _backend = backend;
        _defaultLang = expectedLang;
        _isCjk = SupportedLanguages.Get(expectedLang).IsCjk;

        int threads = Math.Max(1, numThreads);
        string tokensPath = Path.Combine(modelDir, "tokens.txt");

        if (backend == AsrBackendKind.NemotronStreaming)
        {
            string enc = FindFile(modelDir, "encoder*.onnx");
            string dec = FindFile(modelDir, "decoder*.onnx");
            string join = FindFile(modelDir, "joiner*.onnx");

            if (!File.Exists(enc) || !File.Exists(dec) || !File.Exists(join) || !File.Exists(tokensPath))
            {
                throw new InvalidOperationException(
                    $"ASR フォルダ ({modelDir}) に sherpa-onnx 用の ONNX ファイル（encoder*.onnx / decoder*.onnx / joiner*.onnx / tokens.txt）が見つかりません。\n" +
                    $"※ NVIDIA 公式 Nemotron リポジトリは GGUF 形式のため sherpa-onnx では直接読み込めません。設定→モデル管理から「SenseVoiceSmall (INT8 · sherpa-onnx 公式)」を取得してご利用ください。");
            }

            var cfg = new OnlineRecognizerConfig();
            cfg.FeatConfig.SampleRate = SampleRate;
            cfg.FeatConfig.FeatureDim = 128;
            cfg.ModelConfig.Transducer.Encoder = enc;
            cfg.ModelConfig.Transducer.Decoder = dec;
            cfg.ModelConfig.Transducer.Joiner = join;
            cfg.ModelConfig.Tokens = tokensPath;
            cfg.ModelConfig.ModelType = "nemo_transducer";
            cfg.ModelConfig.NumThreads = threads;
            cfg.ModelConfig.Provider = "cpu";
            cfg.EnableEndpoint = 1;
            cfg.Rule1MinTrailingSilence = 1.2f;
            cfg.Rule2MinTrailingSilence = 0.6f;
            cfg.Rule3MinUtteranceLength = 20.0f;

            _onlineRecognizer = new OnlineRecognizer(cfg);
            _onlineStream = _onlineRecognizer.CreateStream();
        }
        else
        {
            string modelOnnx = FindFile(modelDir, "*model*.onnx");
            if (!File.Exists(modelOnnx) || !File.Exists(tokensPath))
            {
                throw new InvalidOperationException(
                    $"SenseVoiceSmall フォルダ ({modelDir}) に model.int8.onnx と tokens.txt が見つかりません。設定→モデル管理から取得してください。");
            }

            var cfg = new OfflineRecognizerConfig();
            cfg.FeatConfig.SampleRate = SampleRate;
            cfg.FeatConfig.FeatureDim = 80;
            cfg.ModelConfig.SenseVoice.Model = modelOnnx;
            cfg.ModelConfig.SenseVoice.UseInverseTextNormalization = 1;
            cfg.ModelConfig.SenseVoice.Language = "auto";
            cfg.ModelConfig.Tokens = tokensPath;
            cfg.ModelConfig.NumThreads = threads;
            cfg.ModelConfig.Provider = "cpu";

            _offlineRecognizer = new OfflineRecognizer(cfg);
        }
    }

    public AsrUpdateEvent PushAudio(ReadOnlySpan<float> pcm16k, int currentSilenceMs = 0, CancellationToken ct = default)
    {
        if (pcm16k.IsEmpty)
            return new AsrUpdateEvent(_channelId, "", _stabilizer.PendingHypothesis, _defaultLang, false);

        if (_backend == AsrBackendKind.NemotronStreaming && _onlineRecognizer is not null && _onlineStream is not null)
        {
            _onlineStream.AcceptWaveform(SampleRate, pcm16k.ToArray());
            while (_onlineRecognizer.IsReady(_onlineStream))
                _onlineRecognizer.Decode(_onlineStream);

            string text = _onlineRecognizer.GetResult(_onlineStream).Text?.Trim() ?? string.Empty;
            bool endpoint = _onlineRecognizer.IsEndpoint(_onlineStream);

            string delta = endpoint
                ? _stabilizer.Flush(text)
                : _stabilizer.Update(text, _isCjk);

            string pending = endpoint ? string.Empty : _stabilizer.PendingHypothesis;
            if (endpoint)
            {
                _onlineRecognizer.Reset(_onlineStream);
                _stabilizer.Reset();
            }

            return new AsrUpdateEvent(_channelId, delta, pending, DetectLanguageHint(text, _defaultLang), endpoint);
        }

        if (_offlineRecognizer is not null)
        {
            // Check if this chunk contains speech energy
            float energy = 0;
            for (int i = 0; i < pcm16k.Length; i++) energy += pcm16k[i] * pcm16k[i];
            float rms = MathF.Sqrt(energy / pcm16k.Length);
            if (rms >= 0.012f)
                _hasSpeechInBuffer = true;

            if (!_hasSpeechInBuffer)
                return new AsrUpdateEvent(_channelId, "", "", _defaultLang, false);

            foreach (float s in pcm16k)
                _slidingBuffer.Add(s);

            using var stream = _offlineRecognizer.CreateStream();
            stream.AcceptWaveform(SampleRate, _slidingBuffer.ToArray());
            _offlineRecognizer.Decode(stream);
            string text = stream.Result.Text?.Trim() ?? string.Empty;
            string lang = DetectLanguageHint(text, _defaultLang);

            bool maxWindowReached = _slidingBuffer.Count >= MaxSlidingSamples;
            bool endpoint = (currentSilenceMs >= 450 || maxWindowReached) && !string.IsNullOrWhiteSpace(text);
            string delta = endpoint
                ? _stabilizer.Flush(text)
                : _stabilizer.Update(text, SupportedLanguages.Get(lang).IsCjk);

            string pending = endpoint ? string.Empty : _stabilizer.PendingHypothesis;
            if (endpoint || maxWindowReached)
            {
                _stabilizer.Reset();
                _slidingBuffer.Clear();
                _hasSpeechInBuffer = false;
            }

            return new AsrUpdateEvent(_channelId, delta, pending, lang, endpoint);
        }

        return new AsrUpdateEvent(_channelId, "", "", _defaultLang, false);
    }

    public AsrUpdateEvent Flush()
    {
        string delta = _stabilizer.Flush();
        _stabilizer.Reset();
        _slidingBuffer.Clear();
        _hasSpeechInBuffer = false;
        if (_onlineRecognizer is not null && _onlineStream is not null)
            _onlineRecognizer.Reset(_onlineStream);
        return new AsrUpdateEvent(_channelId, delta, string.Empty, _defaultLang, true);
    }

    public void Reset()
    {
        _stabilizer.Reset();
        _slidingBuffer.Clear();
        _hasSpeechInBuffer = false;
        if (_onlineRecognizer is not null && _onlineStream is not null)
            _onlineRecognizer.Reset(_onlineStream);
    }

    private static string FindFile(string dir, string pattern)
    {
        if (!Directory.Exists(dir))
            return Path.Combine(dir, pattern.Replace("*", ""));
        var match = Directory.GetFiles(dir, pattern).FirstOrDefault();
        return match ?? Path.Combine(dir, pattern.Replace("*", ""));
    }

    private static string DetectLanguageHint(string text, string fallback)
    {
        if (string.IsNullOrWhiteSpace(text)) return fallback;
        foreach (char c in text)
        {
            if (c is >= '\u3040' and <= '\u30FF') return "ja";
            if (c is >= '\uAC00' and <= '\uD7AF') return "ko";
            if (c is >= '\u4E00' and <= '\u9FFF') return fallback == "ja" ? "ja" : "zh";
        }
        return fallback;
    }

    public void Dispose()
    {
        _onlineStream?.Dispose();
        _onlineRecognizer?.Dispose();
        _offlineRecognizer?.Dispose();
    }
}
