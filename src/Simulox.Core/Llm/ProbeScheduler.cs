using Simulox.Core.Asr;
using Simulox.Core.Config;

namespace Simulox.Core.Llm;

public enum ProbeTriggerReason
{
    None,
    Punctuation,
    ShortSilence,
    IntervalElapsed,
    MaxLengthSafety
}

/// <summary>
/// Event-driven probe trigger to save CPU / memory bandwidth:
/// fires only on punctuation, short silence (~200ms), interval elapsed (600-800ms),
/// or max accumulated length safety cap.
/// </summary>
public sealed class ProbeScheduler
{
    private long _lastProbeTimestampMs;

    public void Reset(long nowMs) => _lastProbeTimestampMs = nowMs;

    public ProbeTriggerReason Evaluate(
        string newlyAppendedText,
        int totalAccumulatedChars,
        int currentSilenceMs,
        long nowMs,
        ProbeConfig config)
    {
        if (totalAccumulatedChars <= 0)
            return ProbeTriggerReason.None;

        if (totalAccumulatedChars >= config.MaxAccumulatedChars)
            return ProbeTriggerReason.MaxLengthSafety;

        if (LocalAgreementStabilizer.ContainsClausePunctuation(newlyAppendedText))
            return ProbeTriggerReason.Punctuation;

        if (currentSilenceMs >= config.SilenceTriggerMs)
            return ProbeTriggerReason.ShortSilence;

        if (_lastProbeTimestampMs == 0 || (nowMs - _lastProbeTimestampMs) >= config.IntervalTriggerMs)
            return ProbeTriggerReason.IntervalElapsed;

        return ProbeTriggerReason.None;
    }

    public void MarkProbed(long nowMs) => _lastProbeTimestampMs = nowMs;
}
