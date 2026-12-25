using Simulox.Core.Config;

namespace Simulox.Core.Asr;

/// <summary>
/// LocalAgreement-2 stabilizer: emits only text prefixes confirmed across two consecutive
/// streaming ASR hypotheses, ensuring committed tokens appended to the LLM KV cache never
/// need to be rolled back due to ASR revisions.
/// </summary>
public sealed class LocalAgreementStabilizer
{
    private string _committed = string.Empty;
    private string _previousHypothesis = string.Empty;

    public string CommittedText => _committed;
    public string PendingHypothesis => _previousHypothesis.Length > _committed.Length
        ? _previousHypothesis[_committed.Length..]
        : string.Empty;

    public void Reset()
    {
        _committed = string.Empty;
        _previousHypothesis = string.Empty;
    }

    /// <summary>
    /// Feeds a new cumulative ASR hypothesis for the current utterance.
    /// Returns the newly stabilized delta (may be empty) that is safe to append to KV.
    /// </summary>
    public string Update(string currentHypothesis, bool isCjk = false)
    {
        var normalized = NormalizeSpaces(currentHypothesis);
        if (string.IsNullOrEmpty(normalized))
            return string.Empty;

        if (string.IsNullOrEmpty(_previousHypothesis))
        {
            _previousHypothesis = normalized;
            return string.Empty;
        }

        int lcp = LongestCommonPrefixLength(_previousHypothesis, normalized);
        int boundary = SnapToSafeBoundary(normalized, lcp, isCjk);

        _previousHypothesis = normalized;

        if (boundary <= _committed.Length)
            return string.Empty;

        string delta = normalized[_committed.Length..boundary];
        _committed = normalized[..boundary];
        return delta;
    }

    /// <summary>
    /// Flushes any remaining unconfirmed hypothesis (e.g. on punctuation or VAD silence endpoint).
    /// </summary>
    public string Flush(string? finalHypothesis = null)
    {
        string target = string.IsNullOrWhiteSpace(finalHypothesis)
            ? _previousHypothesis
            : NormalizeSpaces(finalHypothesis);

        if (string.IsNullOrEmpty(target) || target.Length <= _committed.Length)
            return string.Empty;

        string delta = target[_committed.Length..];
        _committed = target;
        _previousHypothesis = target;
        return delta;
    }

    public static bool EndsWithSentencePunctuation(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return false;
        var trimmed = text.TrimEnd();
        if (trimmed.Length == 0)
            return false;
        char c = trimmed[^1];
        return c is '。' or '！' or '？' or '.' or '!' or '?' or '…';
    }

    public static bool ContainsClausePunctuation(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return false;
        foreach (char c in text)
        {
            if (c is '、' or '，' or ',' or ';' or '；' or ':' or '：' or '。' or '！' or '？' or '.' or '!' or '?' or '…' or '‥')
                return true;
        }
        return false;
    }

    private static string NormalizeSpaces(string text)
    {
        string s = text.Replace('\r', ' ').Replace('\n', ' ').Trim();
        // Collapse ASR punctuation spacing jitter (e.g. "room ," -> "room,") so LCP stays stable
        s = s.Replace(" ,", ",").Replace(" .", ".").Replace(" ?", "?").Replace(" !", "!")
             .Replace(" 、", "、").Replace(" 。", "。");
        while (s.Contains("  "))
            s = s.Replace("  ", " ");
        return s;
    }

    private static int LongestCommonPrefixLength(string a, string b)
    {
        int len = Math.Min(a.Length, b.Length);
        int i = 0;
        while (i < len && a[i] == b[i])
            i++;
        return i;
    }

    private static int SnapToSafeBoundary(string text, int lcp, bool isCjk)
    {
        if (lcp <= 0)
            return 0;
        if (lcp >= text.Length)
            return text.Length;

        if (isCjk || IsCjkChar(text[lcp - 1]))
        {
            // For CJK scripts, never split mid-word inside an ASCII word, Katakana word ("テス|ト"), or Kanji compound ("来|週").
            if (IsAsciiWordChar(text[lcp - 1]) && IsAsciiWordChar(text[lcp]))
            {
                int i = lcp - 1;
                while (i > 0 && IsAsciiWordChar(text[i]))
                    i--;
                return i;
            }
            if (IsKatakana(text[lcp - 1]) && IsKatakana(text[lcp]))
            {
                int i = lcp - 1;
                while (i > 0 && IsKatakana(text[i]))
                    i--;
                return i;
            }
            if (IsKanji(text[lcp - 1]) && IsKanji(text[lcp]))
            {
                int i = lcp - 1;
                while (i > 0 && IsKanji(text[i]))
                    i--;
                return i;
            }
            return lcp;
        }

        // For space-delimited languages (EN, KO, FR, DE, ES, PT, IT), snap back to whitespace/punctuation.
        if (char.IsWhiteSpace(text[lcp]) || IsPunctuation(text[lcp - 1]))
            return lcp;

        int pos = lcp;
        while (pos > 0 && !char.IsWhiteSpace(text[pos - 1]) && !IsPunctuation(text[pos - 1]))
            pos--;
        return pos;
    }

    private static bool IsCjkChar(char c) =>
        c is (>= '\u3040' and <= '\u30FF') or (>= '\u4E00' and <= '\u9FFF') or (>= '\u3000' and <= '\u303F');

    private static bool IsKatakana(char c) =>
        c is (>= '\u30A0' and <= '\u30FF') or 'ー';

    private static bool IsKanji(char c) =>
        c is >= '\u4E00' and <= '\u9FFF';

    private static bool IsAsciiWordChar(char c) =>
        c is (>= 'a' and <= 'z') or (>= 'A' and <= 'Z') or (>= '0' and <= '9') or '\'' or '-';

    private static bool IsPunctuation(char c) =>
        c is '。' or '、' or '！' or '？' or '.' or ',' or '!' or '?' or ';' or ':';
}
