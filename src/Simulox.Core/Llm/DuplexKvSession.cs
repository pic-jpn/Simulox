using System.Runtime.InteropServices;
using System.Text;
using Simulox.Core.Config;

namespace Simulox.Core.Llm;

public interface IDuplexKvSession : IDisposable
{
    bool SupportsPartialRollback { get; }
    bool SupportsStateSnapshot { get; }
    int ContextPerSeq { get; }
    string ModelArchitecture { get; }

    int[] Tokenize(string text, bool addSpecial = false, bool parseSpecial = true);
    string TokenToPiece(int tokenId);
    bool IsEog(int tokenId);
    int GetSeqNextPos(int seqId);
    int GetSeqRemaining(int seqId, int currentPos);
    int DecodeTokens(int seqId, ReadOnlySpan<int> tokens, int startPos, bool needLastLogit);
    float[] GetLogitsSubset(ReadOnlySpan<int> tokenIds);
    bool SeqRemove(int seqId, int p0, int p1);
    byte[]? SaveSeqState(int seqId);
    bool LoadSeqState(int seqId, ReadOnlySpan<byte> state);
    int SampleNext(int seqId, float temperature, int topK, uint seed);
    void ResetSampler(int seqId);
    void SetThreads(int nThreads, int nThreadsBatch);
}

public sealed unsafe class DuplexKvSession : IDuplexKvSession
{
    private readonly nint _handle;
    private readonly object _gate = new();
    private bool _disposed;
    private static string? _customDllPath;
    private static bool _resolverRegistered;

    public bool SupportsPartialRollback { get; }
    public bool SupportsStateSnapshot { get; }
    public int ContextPerSeq { get; }
    public string ModelArchitecture { get; }

    public static void RegisterDllPath(string? dllPath)
    {
        _customDllPath = dllPath;
        if (_resolverRegistered) return;
        _resolverRegistered = true;

        NativeLibrary.SetDllImportResolver(typeof(DuplexKvNative).Assembly, (name, assembly, searchPath) =>
        {
            if (name == "duplex" && !string.IsNullOrWhiteSpace(_customDllPath) && File.Exists(_customDllPath))
            {
                return NativeLibrary.Load(_customDllPath);
            }
            return NativeLibrary.TryLoad(name, assembly, searchPath, out var handle) ? handle : nint.Zero;
        });
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern nint AddDllDirectory(string newDirectory);

    [DllImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    private static extern bool SetDefaultDllDirectories(uint directoryFlags);

    private const uint LOAD_LIBRARY_SEARCH_DEFAULT_DIRS = 0x00001000;

    public static string? AutoDiscoverLlamaBackendDir(string? configuredDir)
    {
        var candidates = new List<string>();
        if (!string.IsNullOrWhiteSpace(configuredDir))
            candidates.Add(configuredDir);

        string? envDir = Environment.GetEnvironmentVariable("DUPLEX_LLAMA_DIR");
        if (!string.IsNullOrWhiteSpace(envDir))
            candidates.Add(envDir);

        candidates.Add(AppContext.BaseDirectory);

        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        foreach (string app in new[] { "Simulox", "DuplexKit" })
        {
            foreach (string sub in new[] { "llama-vulkan", "llama-rocm", "llama-cpu" })
                candidates.Add(Path.Combine(localAppData, app, sub));
        }

        foreach (string dir in candidates)
        {
            if (Directory.Exists(dir) && File.Exists(Path.Combine(dir, "llama.dll")))
                return dir;
        }
        return null;
    }

    public static void PrepareNativeDllSearchPath(string? backendDir)
    {
        if (string.IsNullOrWhiteSpace(backendDir) || !Directory.Exists(backendDir))
            return;

        SetDefaultDllDirectories(LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
        AddDllDirectory(backendDir);
        AddDllDirectory(AppContext.BaseDirectory);

        string currentPath = Environment.GetEnvironmentVariable("PATH") ?? "";
        if (!currentPath.Contains(backendDir, StringComparison.OrdinalIgnoreCase))
            Environment.SetEnvironmentVariable("PATH", backendDir + ";" + currentPath);
    }

    public DuplexKvSession(SimuloxConfig config)
    {
        string? resolvedBackendDir = AutoDiscoverLlamaBackendDir(config.Models.LlmBackendDir);
        if (resolvedBackendDir is null)
        {
            throw new InvalidOperationException(
                "llama.dll / ggml.dll が見つかりませんでした。%LOCALAPPDATA%\\Simulox\\llama-vulkan（または DuplexKit\\llama-vulkan）に llama.cpp の Windows DLL 一式を配置してください。");
        }

        PrepareNativeDllSearchPath(resolvedBackendDir);

        if (!string.IsNullOrWhiteSpace(config.Models.DuplexDllPath))
            RegisterDllPath(config.Models.DuplexDllPath);

        DuplexKvNative.duplex_kv_set_global_log_enabled(0);

        var p = DuplexKvNative.duplex_kv_create_params_v2_default();
        nint modelPtr = Marshal.StringToCoTaskMemUTF8(config.Models.LlmModelPath);
        nint backendPtr = Marshal.StringToCoTaskMemUTF8(resolvedBackendDir);

        try
        {
            p.Base.ModelPath = modelPtr;
            p.Base.MmprojPath = nint.Zero; // Text KV mode
            p.Base.BackendDir = backendPtr;
            p.Base.NCtx = Math.Clamp(config.ContextSize, 1024, 16384);
            p.Base.NSeqMax = 2; // seq_id=0 (self->partner), seq_id=1 (partner->self)
            p.Base.NGpuLayers = config.GpuLayers;
            p.Base.SwaFull = 1;
            p.Base.KvUnified = 1;
            p.NThreads = Math.Max(1, config.Threads.LlmThreads);
            p.NThreadsBatch = Math.Max(1, config.Threads.LlmBatchThreads);
            p.KvCacheTypeK = (int)config.KvCacheType;
            p.KvCacheTypeV = (int)config.KvCacheType;

            byte* errBuf = stackalloc byte[512];
            _handle = DuplexKvNative.duplex_kv_create_ex_v2(ref p, errBuf, 512);
            if (_handle == nint.Zero)
            {
                string err = Marshal.PtrToStringUTF8((nint)errBuf) ?? "Unknown duplex_kv_create_ex_v2 error";
                throw new InvalidOperationException($"Failed to initialize duplex.cpp: {err}");
            }

            SupportsPartialRollback = DuplexKvNative.duplex_kv_supports_partial_rollback(_handle) != 0;
            SupportsStateSnapshot = DuplexKvNative.duplex_kv_supports_state_snapshot(_handle) != 0;
            ContextPerSeq = DuplexKvNative.duplex_kv_get_n_ctx_seq(_handle);
            ModelArchitecture = ReadMeta("general.architecture");
        }
        finally
        {
            Marshal.FreeCoTaskMem(modelPtr);
            if (backendPtr != nint.Zero) Marshal.FreeCoTaskMem(backendPtr);
        }
    }

    private string ReadMeta(string key)
    {
        var keyBytes = Encoding.UTF8.GetBytes(key + '\0');
        byte* outBuf = stackalloc byte[256];
        fixed (byte* kp = keyBytes)
        {
            int len = DuplexKvNative.duplex_kv_get_meta_str(_handle, kp, outBuf, 256);
            return len > 0 ? Encoding.UTF8.GetString(outBuf, len) : "unknown";
        }
    }

    public int[] Tokenize(string text, bool addSpecial = false, bool parseSpecial = true)
    {
        lock (_gate)
        {
            var utf8 = Encoding.UTF8.GetBytes(text);
            int maxTok = Math.Max(16, utf8.Length + 8);
            var buf = new int[maxTok];
            fixed (byte* tp = utf8)
            fixed (int* op = buf)
            {
                int n = DuplexKvNative.duplex_kv_tokenize(_handle, tp, utf8.Length, op, maxTok, addSpecial ? 1 : 0, parseSpecial ? 1 : 0);
                if (n < 0)
                {
                    buf = new int[-n + 4];
                    fixed (int* op2 = buf)
                    {
                        n = DuplexKvNative.duplex_kv_tokenize(_handle, tp, utf8.Length, op2, buf.Length, addSpecial ? 1 : 0, parseSpecial ? 1 : 0);
                    }
                }
                if (n <= 0) return [];
                Array.Resize(ref buf, n);
                return buf;
            }
        }
    }

    public string TokenToPiece(int tokenId)
    {
        lock (_gate)
        {
            byte* buf = stackalloc byte[256];
            int n = DuplexKvNative.duplex_kv_token_to_piece(_handle, tokenId, buf, 256);
            if (n == 0) return string.Empty;
            if (n > 0) return Encoding.UTF8.GetString(buf, n);
            var heap = new byte[-n];
            fixed (byte* hp = heap)
            {
                n = DuplexKvNative.duplex_kv_token_to_piece(_handle, tokenId, hp, heap.Length);
                return n > 0 ? Encoding.UTF8.GetString(hp, n) : string.Empty;
            }
        }
    }

    public bool IsEog(int tokenId)
    {
        lock (_gate) return DuplexKvNative.duplex_kv_is_eog(_handle, tokenId) != 0;
    }

    public int GetSeqNextPos(int seqId)
    {
        lock (_gate) return DuplexKvNative.duplex_kv_get_seq_next_pos(_handle, seqId);
    }

    public int GetSeqRemaining(int seqId, int currentPos)
    {
        lock (_gate) return DuplexKvNative.duplex_kv_get_seq_remaining(_handle, seqId, currentPos);
    }

    public int DecodeTokens(int seqId, ReadOnlySpan<int> tokens, int startPos, bool needLastLogit)
    {
        if (tokens.IsEmpty) return startPos;
        lock (_gate)
        {
            fixed (int* tp = tokens)
            {
                int next = DuplexKvNative.duplex_kv_decode_tokens(_handle, tp, tokens.Length, startPos, seqId, needLastLogit ? 1 : 0);
                if (next < 0)
                {
                    string msg = Marshal.PtrToStringUTF8(DuplexKvNative.duplex_kv_get_last_error_message(_handle)) ?? "decode failed";
                    throw new InvalidOperationException($"duplex_kv_decode_tokens failed (seq={seqId}): {msg}");
                }
                return next;
            }
        }
    }

    public float[] GetLogitsSubset(ReadOnlySpan<int> tokenIds)
    {
        lock (_gate)
        {
            var result = new float[tokenIds.Length];
            fixed (int* ip = tokenIds)
            fixed (float* rp = result)
            {
                int rc = DuplexKvNative.duplex_kv_get_logits_subset(_handle, ip, tokenIds.Length, rp);
                if (rc != 0)
                    throw new InvalidOperationException($"duplex_kv_get_logits_subset failed (rc={rc})");
                return result;
            }
        }
    }

    public bool SeqRemove(int seqId, int p0, int p1)
    {
        lock (_gate) return DuplexKvNative.duplex_kv_seq_rm(_handle, seqId, p0, p1) != 0;
    }

    public byte[]? SaveSeqState(int seqId)
    {
        lock (_gate)
        {
            nuint size = DuplexKvNative.duplex_kv_state_seq_size(_handle, seqId);
            if (size == 0) return null;
            var buf = new byte[(int)size];
            fixed (byte* bp = buf)
            {
                nuint written = DuplexKvNative.duplex_kv_state_seq_save(_handle, seqId, bp, size);
                return written > 0 ? buf : null;
            }
        }
    }

    public bool LoadSeqState(int seqId, ReadOnlySpan<byte> state)
    {
        if (state.IsEmpty) return false;
        lock (_gate)
        {
            fixed (byte* bp = state)
            {
                return DuplexKvNative.duplex_kv_state_seq_load(_handle, seqId, bp, (nuint)state.Length) > 0;
            }
        }
    }

    public int SampleNext(int seqId, float temperature, int topK, uint seed)
    {
        lock (_gate) return DuplexKvNative.duplex_kv_sample_next_seq(_handle, seqId, temperature, topK, seed);
    }

    public void ResetSampler(int seqId)
    {
        lock (_gate) DuplexKvNative.duplex_kv_sampler_reset(_handle, seqId);
    }

    public void SetThreads(int nThreads, int nThreadsBatch)
    {
        lock (_gate) DuplexKvNative.duplex_kv_set_n_threads(_handle, Math.Max(1, nThreads), Math.Max(1, nThreadsBatch));
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed) return;
            _disposed = true;
            if (_handle != nint.Zero)
                DuplexKvNative.duplex_kv_destroy(_handle);
        }
    }
}
