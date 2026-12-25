using System.Text;

namespace Simulox.Core.Llm;

public sealed record WhiteboardSnapshot(
    int SeqId,
    int Revision,
    string AlreadyTranslated,
    string UntranslatedSource,
    string PartnerContext);

/// <summary>
/// Deterministic host-managed Translation Whiteboard (inspired by DuplexKit's Thought Board).
/// Tracks exact already-translated output vs. untranslated committed ASR source so lightweight
/// LLMs (1.7B-2B) never drop clauses or repeat prior chunks during continuous speech.
/// </summary>
public sealed class TranslationWhiteboard
{
    private const int MaxCarryOverChars = 220;

    public int SeqId { get; }
    public int Revision { get; private set; }
    public string RecentSource { get; private set; } = string.Empty;
    public string AlreadyTranslated { get; private set; } = string.Empty;
    public StringBuilder UntranslatedSource { get; } = new();
    public List<string> PartnerContext { get; } = [];

    public TranslationWhiteboard(int seqId)
    {
        SeqId = seqId;
    }

    public void AppendUntranslated(string delta)
    {
        if (string.IsNullOrEmpty(delta)) return;
        UntranslatedSource.Append(delta);
        Revision++;
    }

    public void CommitTranslation(string sourceChunk, string translatedText, bool isTurnFinal)
    {
        string cleanSrc = sourceChunk.Trim();
        if (!string.IsNullOrEmpty(cleanSrc))
        {
            RecentSource = string.IsNullOrEmpty(RecentSource) ? cleanSrc : $"{RecentSource} {cleanSrc}";
            if (RecentSource.Length > MaxCarryOverChars)
                RecentSource = "..." + RecentSource[^MaxCarryOverChars..];
        }

        string clean = translatedText.Trim();
        if (!string.IsNullOrEmpty(clean))
        {
            AlreadyTranslated = string.IsNullOrEmpty(AlreadyTranslated)
                ? clean
                : $"{AlreadyTranslated} {clean}";

            if (AlreadyTranslated.Length > MaxCarryOverChars)
                AlreadyTranslated = "..." + AlreadyTranslated[^MaxCarryOverChars..];
        }

        UntranslatedSource.Clear();
        if (isTurnFinal)
        {
            // Keep only a short trailing context after a finalized sentence
            if (RecentSource.Length > 120) RecentSource = "..." + RecentSource[^120..];
            if (AlreadyTranslated.Length > 120) AlreadyTranslated = "..." + AlreadyTranslated[^120..];
        }

        Revision++;
    }

    public void AddPartnerContext(string partnerTranslation)
    {
        string clean = partnerTranslation.Trim();
        if (string.IsNullOrEmpty(clean)) return;
        PartnerContext.Add(clean);
        while (PartnerContext.Count > 2)
            PartnerContext.RemoveAt(0);
        Revision++;
    }

    public void Clear()
    {
        RecentSource = string.Empty;
        AlreadyTranslated = string.Empty;
        UntranslatedSource.Clear();
        PartnerContext.Clear();
        Revision++;
    }

    public string FormatTurnHeader(string targetLangDisplayName)
    {
        var sb = new StringBuilder();
        sb.AppendLine("[WHITEBOARD]");
        if (PartnerContext.Count > 0)
            sb.AppendLine($"Partner context: {string.Join(" / ", PartnerContext)}");
        if (!string.IsNullOrEmpty(AlreadyTranslated))
            sb.AppendLine($"Already translated (DO NOT repeat or copy nouns from here): {AlreadyTranslated}");
        sb.Append($"Translate ONLY the following new text into natural {targetLangDisplayName}:\n");
        return sb.ToString();
    }

    public WhiteboardSnapshot CreateSnapshot() =>
        new(
            SeqId,
            Revision,
            AlreadyTranslated,
            UntranslatedSource.ToString(),
            string.Join(" / ", PartnerContext));
}
