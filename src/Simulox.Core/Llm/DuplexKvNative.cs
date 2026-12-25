using System.Runtime.InteropServices;

namespace Simulox.Core.Llm;

public enum DuplexKvCacheType
{
    Default = 0,
    F16 = 1,
    Q8_0 = 2,
    Q4_0 = 3
}

[StructLayout(LayoutKind.Sequential)]
public struct DuplexKvCreateParams
{
    public nint ModelPath;
    public nint MmprojPath;
    public nint BackendDir;
    public int NCtx;
    public int NBatch;
    public int NUbatch;
    public int NSeqMax;
    public int NGpuLayers;
    public int SwaFull;
    public int KvUnified;
    public int ImageMaxTokens;
    public int MaxAudioBatchSec;
    public int Verbose;
}

[StructLayout(LayoutKind.Sequential)]
public struct DuplexKvCreateParamsV2
{
    public DuplexKvCreateParams Base;
    public int NThreads;
    public int NThreadsBatch;
    public int KvCacheTypeK;
    public int KvCacheTypeV;
}

/// <summary>
/// P/Invoke bindings to Simulox's extended duplex.dll (ABI v1 + create_ex_v2 / set_n_threads).
/// </summary>
public static unsafe class DuplexKvNative
{
    private const string LibName = "duplex";

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_api_version();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void duplex_kv_set_global_log_enabled(int enabled);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern DuplexKvCreateParamsV2 duplex_kv_create_params_v2_default();

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint duplex_kv_create_ex_v2(
        ref DuplexKvCreateParamsV2 paramsV2,
        byte* errBuf,
        int errBufLen);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_set_n_threads(nint h, int nThreads, int nThreadsBatch);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void duplex_kv_destroy(nint h);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_get_last_error(nint h);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nint duplex_kv_get_last_error_message(nint h);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_supports_partial_rollback(nint h);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_supports_state_snapshot(nint h);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_get_n_ctx_seq(nint h);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_get_meta_str(nint h, byte* key, byte* outBuf, int outLen);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_tokenize(
        nint h,
        byte* text,
        int textLen,
        int* outTokens,
        int maxTokens,
        int addSpecial,
        int parseSpecial);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_token_to_piece(
        nint h,
        int tokenId,
        byte* outBuf,
        int outLen);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_is_eog(nint h, int tokenId);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern void duplex_kv_memory_clear(nint h);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_seq_rm(nint h, int seqId, int p0, int p1);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_get_seq_next_pos(nint h, int seqId);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_get_seq_remaining(nint h, int seqId, int currentPos);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nuint duplex_kv_state_seq_size(nint h, int seqId);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nuint duplex_kv_state_seq_save(nint h, int seqId, byte* dst, nuint size);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern nuint duplex_kv_state_seq_load(nint h, int seqId, byte* src, nuint size);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_decode_tokens(
        nint h,
        int* tokens,
        int nTokens,
        int startPos,
        int seqId,
        int needLastLogit);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_get_logits_subset(
        nint h,
        int* tokenIds,
        int nIds,
        float* outLogits);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_sample_next_seq(
        nint h,
        int seqId,
        float temperature,
        int topK,
        uint seed);

    [DllImport(LibName, CallingConvention = CallingConvention.Cdecl)]
    public static extern int duplex_kv_sampler_reset(nint h, int seqId);
}
