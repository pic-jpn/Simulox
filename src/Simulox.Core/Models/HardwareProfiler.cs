using System.Runtime.InteropServices;
using Simulox.Core.Config;

namespace Simulox.Core.Models;

public sealed record HardwareProfile(
    int LogicalCores,
    double TotalRamGb,
    bool HasVulkanRuntime,
    HardwareTier RecommendedTier,
    ThreadBudgetConfig RecommendedThreads,
    string RecommendedLlmId);

public sealed record ModelFileSpec(string FileName, string Url);

public sealed record ModelCatalogItem(
    string Id,
    string Kind, // "asr" | "llm" | "tts"
    string Name,
    string Description,
    string SizeLabel,
    HardwareTier MinTier,
    string RepoUrl,
    IReadOnlyList<ModelFileSpec> Files,
    bool SelectDirectoryOnComplete = false,
    bool ExternalPageOnly = false);

public static class HardwareProfiler
{
    public static HardwareProfile Detect()
    {
        int cores = Math.Max(2, Environment.ProcessorCount);
        double ramGb = Math.Round(GC.GetGCMemoryInfo().TotalAvailableMemoryBytes / (1024.0 * 1024.0 * 1024.0), 1);
        bool hasVulkan = NativeLibrary.TryLoad("vulkan-1.dll", out var vkHandle);
        if (hasVulkan) NativeLibrary.Free(vkHandle);

        HardwareTier tier = (hasVulkan, ramGb) switch
        {
            (true, >= 24.0) => HardwareTier.MidVram,
            (true, >= 12.0) => HardwareTier.LowVramOrIgpu,
            _ => HardwareTier.CpuOnly
        };

        var threads = RecommendThreads(cores, tier);
        const string recLlm = "gemma-4-e4b-q4";

        return new HardwareProfile(cores, ramGb, hasVulkan, tier, threads, recLlm);
    }

    public static ThreadBudgetConfig RecommendThreads(int logicalCores, HardwareTier tier)
    {
        if (logicalCores <= 6)
        {
            return new ThreadBudgetConfig
            {
                LlmThreads = Math.Max(2, logicalCores - 2),
                LlmBatchThreads = Math.Max(2, logicalCores - 2),
                AsrThreads = 1,
                TtsThreads = 1
            };
        }

        if (tier != HardwareTier.CpuOnly)
        {
            return new ThreadBudgetConfig
            {
                LlmThreads = 2,
                LlmBatchThreads = 4,
                AsrThreads = Math.Min(3, logicalCores / 3),
                TtsThreads = 2
            };
        }

        return new ThreadBudgetConfig
        {
            LlmThreads = Math.Max(2, logicalCores / 2),
            LlmBatchThreads = Math.Max(2, logicalCores / 2),
            AsrThreads = Math.Max(1, logicalCores / 4),
            TtsThreads = Math.Max(1, logicalCores / 4)
        };
    }
}

public static class ModelCatalog
{
    private static ModelFileSpec Hf(string repo, string file) =>
        new(file, $"https://huggingface.co/{repo}/resolve/main/{file}?download=true");

    public static readonly IReadOnlyList<ModelCatalogItem> Items =
    [
        new("nemotron-3.5-asr-0.6b", "asr", "Nemotron 3.5 ASR Streaming 0.6B (Fixed)",
            "560ms streaming speech recognition for JA / EN / ZH / KO.", "~742 MB",
            HardwareTier.CpuOnly,
            "https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b",
            [
                Hf("nvidia/nemotron-3.5-asr-streaming-0.6b", "nemotron-3.5-asr-streaming-0.6b.q8_0.gguf"),
                Hf("nvidia/nemotron-3.5-asr-streaming-0.6b", "config.json"),
                Hf("nvidia/nemotron-3.5-asr-streaming-0.6b", "processor_config.json"),
                Hf("nvidia/nemotron-3.5-asr-streaming-0.6b", "tokenizer.json")
            ],
            SelectDirectoryOnComplete: true),

        new("gemma-4-e4b-q4", "llm", "Gemma 4 E4B IT (Q4_K_M · Fixed)",
            "Real-time clause-by-clause simultaneous interpreter for JA / EN / ZH / KO (duplex.cpp Text KV).", "~4.98 GB",
            HardwareTier.LowVramOrIgpu,
            "https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF",
            [Hf("unsloth/gemma-4-E4B-it-GGUF", "gemma-4-E4B-it-Q4_K_M.gguf")]),

        new("qwen3-tts-0.6b", "tts", "Qwen3-TTS 0.6B (Q4_K · Fixed)",
            "Low-latency streaming PCM TTS for JA / EN / ZH / KO (~761 MB).", "~761 MB",
            HardwareTier.CpuOnly,
            "https://huggingface.co/sakasegawa/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF",
            [Hf("sakasegawa/Qwen3-TTS-12Hz-0.6B-CustomVoice-GGUF", "Qwen3-TTS-12Hz-0.6B-CustomVoice-Q4_K.gguf")],
            SelectDirectoryOnComplete: false),
    ];

    public static ModelCatalogItem? FindById(string id) =>
        Items.FirstOrDefault(m => m.Id.Equals(id, StringComparison.OrdinalIgnoreCase));
}
