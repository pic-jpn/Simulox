using System.Text.Json;
using System.Text.Json.Serialization;

namespace Simulox.Core.Config;

public enum RoutingMode
{
    OnlineMeeting2Ch,
    FaceToFace1Ch
}

public enum TranslationMode
{
    Simultaneous,
    Consecutive
}

public enum AsrBackendKind
{
    NemotronStreaming,
    SenseVoiceSmall
}

public enum TtsBackendKind
{
    Qwen3Tts,
    NeuTtsMini,
    Supertonic3,
    WindowsBuiltIn
}

public enum KvCacheQuantType
{
    Default = 0,
    F16 = 1,
    Q8_0 = 2,
    Q4_0 = 3
}

public enum HardwareTier
{
    CpuOnly,
    LowVramOrIgpu,
    MidVram
}

public sealed record LanguageInfo(string Code, string DisplayName, string NativeName, bool IsCjk);

public static class SupportedLanguages
{
    public static readonly IReadOnlyList<LanguageInfo> All =
    [
        new("ja", "Japanese", "日本語", true),
        new("en", "English", "English", false),
        new("zh", "Chinese", "中文", true),
        new("ko", "Korean", "한국어", false),
    ];

    public static LanguageInfo Get(string code) =>
        All.FirstOrDefault(l => l.Code.Equals(code, StringComparison.OrdinalIgnoreCase)) ?? All[0];

    public static string Normalize(string? code, string fallback = "ja")
    {
        if (!string.IsNullOrWhiteSpace(code))
        {
            var found = All.FirstOrDefault(l => l.Code.Equals(code.Trim(), StringComparison.OrdinalIgnoreCase));
            if (found is not null)
                return found.Code;
        }
        return fallback;
    }

    public static string Opposite(string code) =>
        code.Equals("en", StringComparison.OrdinalIgnoreCase) ? "ja" : "en";
}

public sealed record GlossaryEntry(string Source, string Target, string Note = "");

public sealed record CustomModelEntry(string Id, string Kind, string Name, string Path);

public sealed class ThreadBudgetConfig
{
    public int LlmThreads { get; set; } = 4;
    public int LlmBatchThreads { get; set; } = 4;
    public int AsrThreads { get; set; } = 2;
    public int TtsThreads { get; set; } = 2;
}

public sealed class ProbeConfig
{
    public int SilenceTriggerMs { get; set; } = 180;
    public int IntervalTriggerMs { get; set; } = 500;
    public float CommitThreshold { get; set; } = 0.55f;
    public float FinalThreshold { get; set; } = 0.55f;
    public int MinCommitChars { get; set; } = 4;
    public int MaxAccumulatedChars { get; set; } = 60;
}

public sealed class ModelPathsConfig
{
    public AsrBackendKind AsrBackend { get; set; } = AsrBackendKind.NemotronStreaming;
    public TtsBackendKind TtsBackend { get; set; } = TtsBackendKind.Qwen3Tts;
    public string AsrModelDir { get; set; } = "";
    public string LlmModelPath { get; set; } = "";
    public string LlmBackendDir { get; set; } = "";
    public string DuplexDllPath { get; set; } = "";
    public string NeuTtsModelPath { get; set; } = "";
    public string NeuTtsDllPath { get; set; } = "";
    public string WebRtcAec3DllPath { get; set; } = "";
}

public sealed class AudioRoutingConfig
{
    public string MicDeviceId { get; set; } = "";
    public string LoopbackDeviceId { get; set; } = "";
    public string VirtualMicOutputDeviceId { get; set; } = "";
    public string HeadphoneOutputDeviceId { get; set; } = "";
    public int OriginalAudioDuckingPercent { get; set; } = 15;
    public bool EnableWebRtcAec3 { get; set; } = true;
    public bool EnableNoiseGate { get; set; } = true;
    public bool MuteMicDuringTtsFallback { get; set; } = false;
}

public sealed class VoiceSelectionConfig
{
    public bool UseClonedVoiceCh0 { get; set; } = false;
    public string ClonedProfileIdCh0 { get; set; } = "";
    public string PresetVoiceCh0 { get; set; } = "default-neutral";

    public bool UseClonedVoiceCh1 { get; set; } = false;
    public string ClonedProfileIdCh1 { get; set; } = "";
    public string PresetVoiceCh1 { get; set; } = "default-neutral";
}

public sealed class SimuloxConfig
{
    public RoutingMode RoutingMode { get; set; } = RoutingMode.OnlineMeeting2Ch;
    public TranslationMode TranslationMode { get; set; } = TranslationMode.Simultaneous;
    public string MyLanguage { get; set; } = "ja";
    public string PartnerLanguage { get; set; } = "en";

    public int ContextSize { get; set; } = 4096;
    public int GpuLayers { get; set; } = 99;
    public KvCacheQuantType KvCacheType { get; set; } = KvCacheQuantType.Q8_0;
    public int CompactionKeepTurns { get; set; } = 6;
    public int IdleCompactionMs { get; set; } = 800;

    public ThreadBudgetConfig Threads { get; set; } = new();
    public ProbeConfig Probe { get; set; } = new();
    public ModelPathsConfig Models { get; set; } = new();
    public AudioRoutingConfig Audio { get; set; } = new();
    public VoiceSelectionConfig Voices { get; set; } = new();
    public List<GlossaryEntry> Glossary { get; set; } = [];
    public List<CustomModelEntry> CustomModels { get; set; } = [];

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        WriteIndented = true,
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) }
    };

    public void NormalizeFixedProfile()
    {
        TranslationMode = TranslationMode.Simultaneous;
        MyLanguage = SupportedLanguages.Normalize(MyLanguage, "ja");
        PartnerLanguage = SupportedLanguages.Normalize(PartnerLanguage, SupportedLanguages.Opposite(MyLanguage));
        if (PartnerLanguage.Equals(MyLanguage, StringComparison.OrdinalIgnoreCase))
            PartnerLanguage = SupportedLanguages.Opposite(MyLanguage);
        Models.AsrBackend = AsrBackendKind.NemotronStreaming;
        Models.TtsBackend = TtsBackendKind.Qwen3Tts;
    }

    public static SimuloxConfig LoadOrDefault(string path)
    {
        if (!File.Exists(path))
        {
            var fresh = new SimuloxConfig();
            fresh.NormalizeFixedProfile();
            return fresh;
        }
        try
        {
            var json = File.ReadAllText(path);
            var cfg = JsonSerializer.Deserialize<SimuloxConfig>(json, JsonOptions) ?? new SimuloxConfig();
            cfg.NormalizeFixedProfile();
            return cfg;
        }
        catch
        {
            var fallback = new SimuloxConfig();
            fallback.NormalizeFixedProfile();
            return fallback;
        }
    }

    public void Save(string path)
    {
        NormalizeFixedProfile();
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        File.WriteAllText(path, JsonSerializer.Serialize(this, JsonOptions));
    }
}
