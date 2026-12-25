using System.Text;
using System.Text.RegularExpressions;
using Simulox.Core.Config;

namespace Simulox.Core.Llm;

public enum ProbeDecision
{
    Wait,
    Commit,
    Final
}

public sealed record ProbeResult(
    ProbeDecision Decision,
    float ProbWait,
    float ProbCommit,
    float ProbFinal,
    ProbeTriggerReason TriggerReason);

public sealed record TranslationChunkEvent(
    int SeqId,
    ProbeDecision Decision,
    string SourceChunk,
    string TranslatedText,
    bool IsTurnFinal,
    double ProbeMs,
    double GenerateMs);

public sealed record TurnPair(string Source, string Translation, bool IsFinal = true);

/// <summary>
/// Gemma 4 E4B dedicated bidirectional JA &lt;-&gt; EN Turn-per-Commit Text KV Simultaneous Translator.
/// Manages seq_id=0 (self -&gt; partner) and seq_id=1 (partner -&gt; self) inside a single duplex.cpp instance.
/// Supports early mid-buffer clause splitting so long/multi-clause utterances start translating
/// immediately at natural phrase boundaries instead of waiting for the full sentence to end.
/// </summary>
public sealed class SimultaneousTranslator
{
    private static readonly Regex ControlTagRegex = new(
        @"<\s*/?\s*\|?\s*(?:turn|channel|eos|bos|think|thought)\s*\|?\s*>|<\|[^>]*>|<\s*(?:turn|channel|eos|think)\b[^>\n]*",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private readonly IDuplexKvSession _session;
    private readonly SimuloxConfig _config;
    private readonly SlotState[] _slots = [new(0), new(1)];
    private readonly object _engineLock = new();

    private readonly int _tokW;
    private readonly int _tokC;
    private readonly int _tokF;
    private readonly int[] _tokUserStart;
    private readonly int[] _tokTurnEnd;
    private readonly int[] _tokProbeSuffix;
    private readonly int[] _tokCommitClose;
    private readonly int[] _tokFinalClose;
    private readonly int[] _tokDirectCommitPrefix;
    private readonly int[] _tokDirectFinalPrefix;
    private readonly ChatTemplateTokens _template = ChatTemplateTokens.Gemma4;

    public event Action<int, ProbeResult>? OnProbeEvaluated;
    public event Action<TranslationChunkEvent>? OnTranslationProduced;
    public event Action<WhiteboardSnapshot>? OnWhiteboardUpdated;

    public SimultaneousTranslator(IDuplexKvSession session, SimuloxConfig config)
    {
        _session = session;
        _config = config;

        _tokW = ResolveDecisionToken("W");
        _tokC = ResolveDecisionToken("C");
        _tokF = ResolveDecisionToken("F");

        string probeSuffix = _template.TurnEnd + _template.AssistantStartNoThink + "[";
        _tokUserStart = _session.Tokenize(_template.UserStart, addSpecial: false, parseSpecial: true);
        _tokTurnEnd = _session.Tokenize(_template.TurnEnd, addSpecial: false, parseSpecial: true);
        _tokProbeSuffix = _session.Tokenize(probeSuffix, addSpecial: false, parseSpecial: true);
        _tokCommitClose = _session.Tokenize("C]", addSpecial: false, parseSpecial: false);
        _tokFinalClose = _session.Tokenize("F]", addSpecial: false, parseSpecial: false);
        _tokDirectCommitPrefix = _session.Tokenize(probeSuffix + "C]", addSpecial: false, parseSpecial: true);
        _tokDirectFinalPrefix = _session.Tokenize(probeSuffix + "F]", addSpecial: false, parseSpecial: true);

        string myLang = SupportedLanguages.Normalize(config.MyLanguage, "ja");
        string partnerLang = SupportedLanguages.Normalize(config.PartnerLanguage, SupportedLanguages.Opposite(myLang));
        if (partnerLang.Equals(myLang, StringComparison.OrdinalIgnoreCase))
            partnerLang = SupportedLanguages.Opposite(myLang);

        InitializeSlot(0, myLang, partnerLang);
        InitializeSlot(1, partnerLang, myLang);
    }

    private int ResolveDecisionToken(string tagChar)
    {
        var openBracket = _session.Tokenize("[", addSpecial: false, parseSpecial: false);
        var pair = _session.Tokenize("[" + tagChar, addSpecial: false, parseSpecial: false);
        if (openBracket.Length > 0 && pair.Length == openBracket.Length + 1 && pair[0] == openBracket[0])
            return pair[^1];

        var single = _session.Tokenize(tagChar, addSpecial: false, parseSpecial: false);
        return single.Length > 0 ? single[0] : 0;
    }

    public void InitializeSlot(int seqId, string sourceLang, string targetLang)
    {
        lock (_engineLock)
        {
            var slot = _slots[seqId];
            slot.SourceLang = SupportedLanguages.Normalize(sourceLang, "ja");
            slot.TargetLang = SupportedLanguages.Normalize(targetLang, SupportedLanguages.Opposite(slot.SourceLang));
            if (slot.TargetLang.Equals(slot.SourceLang, StringComparison.OrdinalIgnoreCase))
                slot.TargetLang = SupportedLanguages.Opposite(slot.SourceLang);
            slot.ResetTurn();
            slot.RecentTurns.Clear();
            slot.PendingPartnerContext = null;
            slot.Whiteboard.Clear();

            _session.SeqRemove(seqId, 0, -1);
            _session.ResetSampler(seqId);

            string initialPrefix = BuildInitialKvPrefix(slot.SourceLang, slot.TargetLang, _config.Glossary);
            var tokens = _session.Tokenize(initialPrefix, addSpecial: true, parseSpecial: true);
            slot.CurrentPos = _session.DecodeTokens(seqId, tokens, 0, needLastLogit: false);
            slot.SystemEndPos = slot.CurrentPos;
        }
    }

    /// <summary>
    /// Appends stabilized ASR text (never rolled back) to the active user turn and runs
    /// early clause splitting + event-driven 1-token non-destructive probing ([W]/[C]/[F]).
    /// </summary>
    public TranslationChunkEvent? FeedCommittedAsrText(
        int seqId,
        string committedDelta,
        int currentSilenceMs,
        long nowMs,
        CancellationToken ct = default)
    {
        lock (_engineLock)
        {
            var slot = _slots[seqId];
            slot.LastActivityMs = nowMs;

            if (!slot.InUserTurn && IsOnlyPunctuationOrWhitespace(committedDelta))
                return null;

            if (!slot.InUserTurn
                && slot.SourceLang.Equals("ja", StringComparison.OrdinalIgnoreCase)
                && slot.RecentTurns.Count > 0
                && IsStandaloneJapaneseEndingFragment(committedDelta))
            {
                return null;
            }

            if (!slot.InUserTurn)
                OpenUserTurn(slot, nowMs);

            if (!string.IsNullOrEmpty(committedDelta))
            {
                string pieceToAppend = committedDelta;
                if (slot.AccumulatedSource.Length == 0)
                    pieceToAppend = pieceToAppend.TrimStart(',', '、', '，', ' ', '\t');

                if (string.IsNullOrEmpty(pieceToAppend))
                    return null;

                if (slot.AccumulatedSource.Length > 0
                    && !char.IsWhiteSpace(slot.AccumulatedSource[^1])
                    && !char.IsWhiteSpace(pieceToAppend[0])
                    && pieceToAppend[0] is not ('.' or ',' or '!' or '?' or ';' or ':' or '。' or '、' or '！' or '？' or '…' or '‥')
                    && !SupportedLanguages.Get(slot.SourceLang).IsCjk)
                {
                    pieceToAppend = " " + pieceToAppend;
                }

                // Zero-rollback fast path: if appending pieceToAppend creates an early clause split
                // past the already-encoded prefix, encode ONLY the head delta, translate immediately,
                // and then open the next turn with the remainder (no KV rollback or double-encoding).
                int prevLen = slot.AccumulatedSource.Length;
                string candidateFull = prevLen == 0 ? pieceToAppend : slot.AccumulatedSource.ToString() + pieceToAppend;
                if (TryFindEarlyClauseSplit(candidateFull, slot.SourceLang, _config.Probe.MinCommitChars, out int splitLen, out bool isFinalBoundary)
                    && splitLen >= prevLen)
                {
                    string headDelta = candidateFull[prevLen..splitLen];
                    string head = candidateFull[..splitLen].Trim();
                    string remainder = candidateFull[splitLen..].TrimStart();
                    if (!string.IsNullOrWhiteSpace(head) && !string.IsNullOrWhiteSpace(remainder))
                    {
                        if (!string.IsNullOrEmpty(headDelta))
                        {
                            var headDeltaToks = _session.Tokenize(headDelta, addSpecial: false, parseSpecial: false);
                            slot.CurrentPos = _session.DecodeTokens(seqId, headDeltaToks, slot.CurrentPos, needLastLogit: false);
                            slot.AccumulatedSource.Append(headDelta);
                            slot.Whiteboard.AppendUntranslated(headDelta);
                        }

                        var decision = isFinalBoundary ? ProbeDecision.Final : ProbeDecision.Commit;
                        var probeResult = new ProbeResult(decision, 0f, isFinalBoundary ? 0f : 1f, isFinalBoundary ? 1f : 0f, ProbeTriggerReason.Punctuation);
                        OnProbeEvaluated?.Invoke(slot.SeqId, probeResult);

                        var earlyFastEvt = GenerateDirectDecision(slot, decision, probeMs: 0.0, ct);
                        if (earlyFastEvt is not null)
                        {
                            OpenUserTurn(slot, nowMs);
                            var remToks = _session.Tokenize(remainder, addSpecial: false, parseSpecial: false);
                            slot.CurrentPos = _session.DecodeTokens(seqId, remToks, slot.CurrentPos, needLastLogit: false);
                            slot.AccumulatedSource.Append(remainder);
                            slot.Whiteboard.AppendUntranslated(remainder);
                            OnWhiteboardUpdated?.Invoke(slot.Whiteboard.CreateSnapshot());
                            return earlyFastEvt;
                        }

                        // Empty generation fallback: encode remainder into the still-open turn
                        var fallbackRemToks = _session.Tokenize(remainder, addSpecial: false, parseSpecial: false);
                        slot.CurrentPos = _session.DecodeTokens(seqId, fallbackRemToks, slot.CurrentPos, needLastLogit: false);
                        slot.AccumulatedSource.Append(remainder);
                        slot.Whiteboard.AppendUntranslated(remainder);
                        OnWhiteboardUpdated?.Invoke(slot.Whiteboard.CreateSnapshot());
                        return null;
                    }
                }

                var textTokens = _session.Tokenize(pieceToAppend, addSpecial: false, parseSpecial: false);
                slot.CurrentPos = _session.DecodeTokens(seqId, textTokens, slot.CurrentPos, needLastLogit: false);
                slot.AccumulatedSource.Append(pieceToAppend);
                slot.Whiteboard.AppendUntranslated(pieceToAppend);
                OnWhiteboardUpdated?.Invoke(slot.Whiteboard.CreateSnapshot());
            }

            // 1. Check for an internal clause/sentence boundary FIRST so multi-clause deltas
            //    immediately emit the first clause instead of waiting for the end of the utterance.
            if (TryCommitEarlyClause(slot, nowMs, ct, out var earlyEvt))
                return earlyEvt;

            var trigger = slot.Scheduler.Evaluate(
                committedDelta,
                slot.AccumulatedSource.Length,
                currentSilenceMs,
                nowMs,
                _config.Probe);

            if (trigger == ProbeTriggerReason.None)
                return null;

            slot.Scheduler.MarkProbed(nowMs);
            return ExecuteProbeAndMaybeTranslate(slot, trigger, currentSilenceMs, nowMs, ct);
        }
    }

    /// <summary>
    /// Drains any remaining ready clauses left in the active buffer after an early split commit.
    /// Useful when ASR emits a long multi-clause chunk in a single delta.
    /// </summary>
    public List<TranslationChunkEvent> DrainReadyClauses(
        int seqId,
        int currentSilenceMs,
        long nowMs,
        CancellationToken ct = default,
        int maxClauses = 6)
    {
        var results = new List<TranslationChunkEvent>();
        for (int i = 0; i < maxClauses && !ct.IsCancellationRequested; i++)
        {
            TranslationChunkEvent? next;
            lock (_engineLock)
            {
                var slot = _slots[seqId];
                if (!slot.InUserTurn || slot.AccumulatedSource.Length == 0)
                    break;

                if (TryCommitEarlyClause(slot, nowMs, ct, out var earlyEvt))
                {
                    next = earlyEvt;
                }
                else
                {
                    string remaining = slot.AccumulatedSource.ToString().TrimEnd();
                    if (remaining.Length == 0)
                        break;

                    bool endsWithPunct = remaining[^1] is '。' or '！' or '？' or '.' or '!' or '?' or '、' or '，' or ',' or ';' or '；' or ':' or '：' or '…' or '‥';
                    if (!endsWithPunct && currentSilenceMs < 550)
                        break;

                    var trigger = currentSilenceMs >= 550
                        ? ProbeTriggerReason.ShortSilence
                        : ProbeTriggerReason.Punctuation;

                    slot.Scheduler.MarkProbed(nowMs);
                    next = ExecuteProbeAndMaybeTranslate(slot, trigger, currentSilenceMs, nowMs, ct);
                }
            }

            if (next is null)
                break;
            results.Add(next);
        }
        return results;
    }

    public bool HasPendingSource(int seqId)
    {
        lock (_engineLock)
        {
            if (seqId < 0 || seqId >= _slots.Length)
                return false;
            var slot = _slots[seqId];
            return slot.InUserTurn && slot.AccumulatedSource.Length > 0;
        }
    }

    public bool TryCompactIfIdle(int seqId, long nowMs)
    {
        lock (_engineLock)
        {
            var slot = _slots[seqId];
            if (slot.InUserTurn) return false;
            if (nowMs - slot.LastActivityMs < _config.IdleCompactionMs) return false;

            int ctxLimit = Math.Max(512, _session.ContextPerSeq);
            if (slot.CurrentPos < (int)(ctxLimit * 0.75))
                return false;

            _session.SeqRemove(seqId, 0, -1);
            _session.ResetSampler(seqId);

            var sb = new StringBuilder();
            sb.Append(BuildInitialKvPrefix(slot.SourceLang, slot.TargetLang, _config.Glossary));

            int keep = Math.Clamp(_config.CompactionKeepTurns, 2, 8);
            var keptTurns = slot.RecentTurns.TakeLast(keep).ToList();
            foreach (var pair in keptTurns)
            {
                string tag = pair.IsFinal ? "[F]" : "[C]";
                sb.Append(_template.UserStart).Append(pair.Source).Append(_template.TurnEnd);
                sb.Append(_template.AssistantStartNoThink).Append(tag).Append(pair.Translation).Append(_template.TurnEnd);
            }

            var tokens = _session.Tokenize(sb.ToString(), addSpecial: true, parseSpecial: true);
            slot.CurrentPos = _session.DecodeTokens(seqId, tokens, 0, needLastLogit: false);
            slot.RecentTurns.Clear();
            slot.RecentTurns.AddRange(keptTurns);
            return true;
        }
    }

    private void OpenUserTurn(SlotState slot, long nowMs)
    {
        slot.TurnStartPos = slot.CurrentPos;
        int[] openTokens;
        if (string.IsNullOrWhiteSpace(slot.PendingPartnerContext))
        {
            openTokens = _tokUserStart;
        }
        else
        {
            var openSb = new StringBuilder();
            openSb.Append(_template.UserStart);
            openSb.Append("[Context: ").Append(slot.PendingPartnerContext).Append("]\n");
            slot.PendingPartnerContext = null;
            openTokens = _session.Tokenize(openSb.ToString(), addSpecial: false, parseSpecial: true);
        }

        slot.CurrentPos = _session.DecodeTokens(slot.SeqId, openTokens, slot.CurrentPos, needLastLogit: false);
        slot.InUserTurn = true;
        slot.Scheduler.Reset(nowMs);
    }

    /// <summary>
    /// If the accumulated buffer already contains a completed clause or sentence followed by more text,
    /// commits ONLY the first clause immediately (keeping KV consistent) and leaves the remainder
    /// open in the next user turn.
    /// </summary>
    private bool TryCommitEarlyClause(
        SlotState slot,
        long nowMs,
        CancellationToken ct,
        out TranslationChunkEvent? evt)
    {
        evt = null;
        string full = slot.AccumulatedSource.ToString();
        if (!TryFindEarlyClauseSplit(full, slot.SourceLang, _config.Probe.MinCommitChars, out int splitLen, out bool isFinalBoundary))
            return false;

        string head = full[..splitLen].Trim();
        string remainder = full[splitLen..].TrimStart();
        if (string.IsNullOrWhiteSpace(head) || string.IsNullOrWhiteSpace(remainder))
            return false;

        // Snapshot fallback only when partial rollback is unavailable
        byte[]? snapshot = !_session.SupportsPartialRollback && _session.SupportsStateSnapshot
            ? _session.SaveSeqState(slot.SeqId)
            : null;

        // Roll back the active user turn and re-encode only the completed head clause
        int savedTurnStart = slot.TurnStartPos;
        RollbackTo(slot, savedTurnStart, snapshot);
        OpenUserTurn(slot, nowMs);

        var headToks = _session.Tokenize(head, addSpecial: false, parseSpecial: false);
        slot.CurrentPos = _session.DecodeTokens(slot.SeqId, headToks, slot.CurrentPos, needLastLogit: false);
        slot.AccumulatedSource.Clear();
        slot.AccumulatedSource.Append(head);

        var decision = isFinalBoundary ? ProbeDecision.Final : ProbeDecision.Commit;
        var probeResult = new ProbeResult(decision, 0f, isFinalBoundary ? 0f : 1f, isFinalBoundary ? 1f : 0f, ProbeTriggerReason.Punctuation);
        OnProbeEvaluated?.Invoke(slot.SeqId, probeResult);

        evt = GenerateDirectDecision(slot, decision, probeMs: 0.0, ct);
        if (evt is null)
        {
            // Restore full buffer on empty generation
            RollbackTo(slot, savedTurnStart, snapshot);
            OpenUserTurn(slot, nowMs);
            var fullToks = _session.Tokenize(full, addSpecial: false, parseSpecial: false);
            slot.CurrentPos = _session.DecodeTokens(slot.SeqId, fullToks, slot.CurrentPos, needLastLogit: false);
            slot.AccumulatedSource.Clear();
            slot.AccumulatedSource.Append(full);
            return false;
        }

        // Open a fresh user turn containing ONLY the untranslated remainder
        OpenUserTurn(slot, nowMs);
        var remToks = _session.Tokenize(remainder, addSpecial: false, parseSpecial: false);
        slot.CurrentPos = _session.DecodeTokens(slot.SeqId, remToks, slot.CurrentPos, needLastLogit: false);
        slot.AccumulatedSource.Append(remainder);
        slot.Whiteboard.AppendUntranslated(remainder);
        OnWhiteboardUpdated?.Invoke(slot.Whiteboard.CreateSnapshot());
        return true;
    }

    private TranslationChunkEvent? ExecuteProbeAndMaybeTranslate(
        SlotState slot,
        ProbeTriggerReason trigger,
        int currentSilenceMs,
        long nowMs,
        CancellationToken ct)
    {
        string accumulated = slot.AccumulatedSource.ToString();

        // Fast-path deterministic decisions BEFORE touching the LLM (saves ~40-75ms per clause!)
        if (TryGetDeterministicDecision(accumulated, slot.SourceLang, trigger, currentSilenceMs, out var detDecision))
        {
            var detResult = detDecision switch
            {
                ProbeDecision.Final => new ProbeResult(ProbeDecision.Final, 0f, 0f, 1f, trigger),
                ProbeDecision.Commit => new ProbeResult(ProbeDecision.Commit, 0f, 1f, 0f, trigger),
                _ => new ProbeResult(ProbeDecision.Wait, 1f, 0f, 0f, trigger)
            };
            OnProbeEvaluated?.Invoke(slot.SeqId, detResult);

            if (detDecision == ProbeDecision.Wait)
                return null;

            return GenerateDirectDecision(slot, detDecision, probeMs: 0.0, ct);
        }

        var swProbe = System.Diagnostics.Stopwatch.StartNew();
        int posBeforeProbe = slot.CurrentPos;

        byte[]? snapshot = !_session.SupportsPartialRollback && _session.SupportsStateSnapshot
            ? _session.SaveSeqState(slot.SeqId)
            : null;

        slot.CurrentPos = _session.DecodeTokens(slot.SeqId, _tokProbeSuffix, posBeforeProbe, needLastLogit: true);

        var logits = _session.GetLogitsSubset([_tokW, _tokC, _tokF]);
        var (pW, pC, pF) = Softmax3(logits[0], logits[1], logits[2]);

        var decision = DecideAction(pW, pC, pF, accumulated, slot.SourceLang, trigger, currentSilenceMs);
        swProbe.Stop();

        var probeResult = new ProbeResult(decision, pW, pC, pF, trigger);
        OnProbeEvaluated?.Invoke(slot.SeqId, probeResult);

        if (decision == ProbeDecision.Wait)
        {
            RollbackTo(slot, posBeforeProbe, snapshot);
            return null;
        }

        // Already decoded _tokProbeSuffix, now decode decision close tag ("C]" or "F]") and generate
        int[] closeToks = decision == ProbeDecision.Final ? _tokFinalClose : _tokCommitClose;
        slot.CurrentPos = _session.DecodeTokens(slot.SeqId, closeToks, slot.CurrentPos, needLastLogit: true);
        return GenerateTranslationBody(slot, posBeforeProbe, decision, snapshot, swProbe.Elapsed.TotalMilliseconds, ct);
    }

    /// <summary>
    /// Single-pass direct commit/final decode: merges probeSuffix + "C]"/"F]" into ONE DecodeTokens call,
    /// eliminating an entire LLM forward pass (~35-45ms) whenever the decision is already known.
    /// </summary>
    private TranslationChunkEvent? GenerateDirectDecision(
        SlotState slot,
        ProbeDecision decision,
        double probeMs,
        CancellationToken ct)
    {
        int posBeforeProbe = slot.CurrentPos;
        byte[]? snapshot = !_session.SupportsPartialRollback && _session.SupportsStateSnapshot
            ? _session.SaveSeqState(slot.SeqId)
            : null;

        int[] directPrefix = decision == ProbeDecision.Final ? _tokDirectFinalPrefix : _tokDirectCommitPrefix;
        slot.CurrentPos = _session.DecodeTokens(slot.SeqId, directPrefix, posBeforeProbe, needLastLogit: true);

        return GenerateTranslationBody(slot, posBeforeProbe, decision, snapshot, probeMs, ct);
    }

    private TranslationChunkEvent? GenerateTranslationBody(
        SlotState slot,
        int posBeforeProbe,
        ProbeDecision decision,
        byte[]? snapshot,
        double probeMs,
        CancellationToken ct)
    {
        var swGen = System.Diagnostics.Stopwatch.StartNew();

        var translated = new StringBuilder();
        int maxGenTokens = Math.Clamp(slot.AccumulatedSource.Length * 3 + 24, 32, 160);
        int leadingNewlines = 0;

        for (int step = 0; step < maxGenTokens && !ct.IsCancellationRequested; step++)
        {
            int nextTok = _session.SampleNext(slot.SeqId, temperature: 0.0f, topK: 1, seed: 42u);
            if (nextTok < 0 || _session.IsEog(nextTok))
                break;

            string piece = _session.TokenToPiece(nextTok);
            if (string.IsNullOrEmpty(piece))
            {
                slot.CurrentPos = _session.DecodeTokens(slot.SeqId, [nextTok], slot.CurrentPos, needLastLogit: true);
                continue;
            }

            if (ContainsControlTokenFragment(piece))
            {
                if (ContainsStopMarker(piece, out int pieceCut) && pieceCut > 0)
                    translated.Append(piece[..pieceCut]);
                else
                {
                    string cleaned = CleanGeneratedTranslation(piece);
                    if (!string.IsNullOrEmpty(cleaned))
                        translated.Append(cleaned);
                }
                break;
            }

            if (piece.Contains('\n') || piece.Contains('\r'))
            {
                int nl = piece.IndexOfAny(['\n', '\r']);
                if (nl > 0)
                    translated.Append(piece[..nl]);

                if (translated.Length > 0)
                    break;

                leadingNewlines++;
                if (leadingNewlines > 2)
                    break;
                slot.CurrentPos = _session.DecodeTokens(slot.SeqId, [nextTok], slot.CurrentPos, needLastLogit: true);
                continue;
            }

            translated.Append(piece);
            string cur = translated.ToString();
            if (ContainsStopMarker(cur, out int cutIdx))
            {
                translated.Length = cutIdx;
                break;
            }
            if (TryTrimRepetitionLoop(cur, out int repeatCutIdx))
            {
                translated.Length = repeatCutIdx;
                break;
            }

            slot.CurrentPos = _session.DecodeTokens(slot.SeqId, [nextTok], slot.CurrentPos, needLastLogit: true);
        }

        string sourceChunk = slot.AccumulatedSource.ToString().Trim();
        string translatedText = CleanGeneratedTranslation(translated.ToString());
        swGen.Stop();

        if (string.IsNullOrWhiteSpace(translatedText))
        {
            RollbackTo(slot, posBeforeProbe, snapshot);
            return null;
        }

        slot.CurrentPos = _session.DecodeTokens(slot.SeqId, _tokTurnEnd, slot.CurrentPos, needLastLogit: false);

        slot.RecentTurns.Add(new TurnPair(sourceChunk, translatedText, decision == ProbeDecision.Final));
        if (slot.RecentTurns.Count > 16)
            slot.RecentTurns.RemoveAt(0);

        slot.Whiteboard.CommitTranslation(sourceChunk, translatedText, decision == ProbeDecision.Final);
        OnWhiteboardUpdated?.Invoke(slot.Whiteboard.CreateSnapshot());

        if (decision == ProbeDecision.Final)
        {
            int otherSeq = slot.SeqId == 0 ? 1 : 0;
            var other = _slots[otherSeq];
            other.PendingPartnerContext = translatedText.Length > 100 ? translatedText[..100] : translatedText;
            other.Whiteboard.AddPartnerContext(translatedText);
            OnWhiteboardUpdated?.Invoke(other.Whiteboard.CreateSnapshot());
        }

        slot.ResetTurn();

        var evt = new TranslationChunkEvent(
            slot.SeqId,
            decision,
            sourceChunk,
            translatedText,
            decision == ProbeDecision.Final,
            probeMs,
            swGen.Elapsed.TotalMilliseconds);

        OnTranslationProduced?.Invoke(evt);
        return evt;
    }

    private void RollbackTo(SlotState slot, int targetPos, byte[]? snapshot)
    {
        if (_session.SupportsPartialRollback)
        {
            _session.SeqRemove(slot.SeqId, targetPos, -1);
        }
        else if (snapshot is not null)
        {
            _session.LoadSeqState(slot.SeqId, snapshot);
        }
        slot.CurrentPos = targetPos;
    }

    /// <summary>
    /// Finds an early clause or sentence split point inside accumulated text when more text already follows it.
    /// </summary>
    public static bool TryFindEarlyClauseSplit(
        string text,
        string sourceLang,
        int configuredMinChars,
        out int splitLength,
        out bool isFinalBoundary)
    {
        splitLength = 0;
        isFinalBoundary = false;

        if (string.IsNullOrWhiteSpace(text))
            return false;

        bool isJa = sourceLang.Equals("ja", StringComparison.OrdinalIgnoreCase);
        bool isZh = sourceLang.Equals("zh", StringComparison.OrdinalIgnoreCase);
        bool isKo = sourceLang.Equals("ko", StringComparison.OrdinalIgnoreCase);
        bool isCjk = isJa || isZh;
        int minChars = isCjk
            ? Math.Max(3, Math.Min(configuredMinChars, 6))
            : isKo ? Math.Max(4, Math.Min(configuredMinChars, 8)) : Math.Max(6, configuredMinChars);
        string trimmedEnd = text.TrimEnd();

        // 1. Explicit punctuation boundary with remaining text after it
        for (int i = 0; i < trimmedEnd.Length - 1; i++)
        {
            char c = trimmedEnd[i];
            bool isSentenceEnd = c is '。' or '！' or '？' or '.' or '!' or '?';
            bool isClausePunct = c is '、' or '，' or ',' or ';' or '；' or ':' or '：' or '…' or '‥';

            if (!isSentenceEnd && !isClausePunct)
                continue;

            // Never split inside decimal numbers, versions, or thousand separators (e.g. "0.5", "3.14", "1,000")
            if ((c == '.' || c == ',')
                && i > 0 && char.IsDigit(trimmedEnd[i - 1])
                && i + 1 < trimmedEnd.Length && char.IsDigit(trimmedEnd[i + 1]))
            {
                continue;
            }

            // Consume contiguous punctuation (e.g. "…？", "、 ", "...")
            int end = i + 1;
            while (end < trimmedEnd.Length && trimmedEnd[end] is '。' or '！' or '？' or '.' or '!' or '?' or '…' or '‥' or '、' or '，' or ',')
            {
                if (trimmedEnd[end] is '。' or '！' or '？' or '.' or '!' or '?')
                    isSentenceEnd = true;
                end++;
            }

            if (end >= trimmedEnd.Length)
                break;

            // Skip short filler interjection like "え…" only if total buffer is still tiny
            if (isCjk && end < minChars && trimmedEnd.Length < 10)
            {
                i = end - 1;
                continue;
            }

            // Ensure non-punctuation content remains after the split point
            if (trimmedEnd[end..].Trim().Length >= (isCjk ? 2 : 3))
            {
                splitLength = end;
                isFinalBoundary = isSentenceEnd;
                return true;
            }
        }

        // 2. Japanese natural clause connector split when no punctuation appears in a long run (>= 16 chars)
        if (isJa && trimmedEnd.Length >= 16)
        {
            string[] connectors =
            [
                "んですが", "んですけど", "んですか", "なければ", "ければ", "ますが", "ですが",
                "けれど", "なのに", "ながら", "ので", "から", "けど", "では", "して", "おり"
            ];
            int bestEnd = -1;
            foreach (var conn in connectors)
            {
                int idx = trimmedEnd.IndexOf(conn, StringComparison.Ordinal);
                while (idx >= 0)
                {
                    int end = idx + conn.Length;
                    // Do not split "して" inside progressive/polite forms like "してる", "している", "してます", "してた"
                    if (conn == "して" && end < trimmedEnd.Length && trimmedEnd[end] is 'る' or 'い' or 'ま' or 'た' or 'お' or 'く' or 'み')
                    {
                        idx = trimmedEnd.IndexOf(conn, idx + 1, StringComparison.Ordinal);
                        continue;
                    }
                    while (end < trimmedEnd.Length && trimmedEnd[end] is '、' or '，' or '…' or '‥')
                        end++;
                    if (end >= 6 && end < trimmedEnd.Length - 4)
                    {
                        if (bestEnd < 0 || end < bestEnd)
                            bestEnd = end;
                        break;
                    }
                    idx = trimmedEnd.IndexOf(conn, idx + 1, StringComparison.Ordinal);
                }
            }
            if (bestEnd > 0)
            {
                splitLength = bestEnd;
                isFinalBoundary = false;
                return true;
            }
        }

        // 3. Chinese natural clause connector split when no punctuation appears in a long run (>= 16 chars)
        if (isZh && trimmedEnd.Length >= 16)
        {
            string[] zhSplitBefore = ["但是", "不过", "所以", "因此", "而且", "然后", "另外", "但是", "可是", "因为", "如果"];
            int bestSplit = -1;
            foreach (var conn in zhSplitBefore)
            {
                int idx = trimmedEnd.IndexOf(conn, 6, StringComparison.Ordinal);
                if (idx >= 6 && idx <= trimmedEnd.Length - 6)
                {
                    if (bestSplit < 0 || idx < bestSplit)
                        bestSplit = idx;
                }
            }
            if (bestSplit > 0)
            {
                splitLength = bestSplit;
                isFinalBoundary = false;
                return true;
            }
        }

        // 4. Korean natural clause connector split at space boundaries when no punctuation appears (>= 18 chars)
        if (isKo && trimmedEnd.Length >= 18)
        {
            string[] koConnectors = ["는데 ", "지만 ", "니까 ", "면서 ", "거나 ", "해서 ", "하고 ", "고 "];
            int bestEnd = -1;
            foreach (var conn in koConnectors)
            {
                int idx = trimmedEnd.IndexOf(conn, 5, StringComparison.Ordinal);
                if (idx >= 5)
                {
                    int end = idx + conn.Length;
                    if (end >= 7 && end <= trimmedEnd.Length - 5)
                    {
                        if (bestEnd < 0 || end < bestEnd)
                            bestEnd = end;
                    }
                }
            }
            if (bestEnd > 0)
            {
                splitLength = bestEnd;
                isFinalBoundary = false;
                return true;
            }
        }

        return false;
    }

    private static bool IsOnlyPunctuationOrWhitespace(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return true;
        foreach (char c in text)
        {
            if (!char.IsWhiteSpace(c) && !char.IsPunctuation(c))
                return false;
        }
        return true;
    }

    private static readonly HashSet<string> StandaloneJapaneseEndingFragments = new(StringComparer.Ordinal)
    {
        "んですか", "るんですか", "のですか", "ですか", "ますか", "か",
        "ですね", "ますね", "ですよ", "ますよ", "なの", "かな", "よね", "ね", "よ"
    };

    public static bool IsStandaloneJapaneseEndingFragment(string? text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return false;
        string core = text.Trim().Trim('。', '、', '，', '！', '？', '.', ',', '!', '?', '…', '‥', ' ', '\t');
        return core.Length > 0 && StandaloneJapaneseEndingFragments.Contains(core);
    }

    private static bool ContainsControlTokenFragment(string piece) =>
        piece.Contains("<turn", StringComparison.OrdinalIgnoreCase)
        || piece.Contains("</turn", StringComparison.OrdinalIgnoreCase)
        || piece.Contains("<|turn", StringComparison.OrdinalIgnoreCase)
        || piece.Contains("<|channel", StringComparison.OrdinalIgnoreCase)
        || piece.Contains("<channel", StringComparison.OrdinalIgnoreCase)
        || piece.Contains("<eos", StringComparison.OrdinalIgnoreCase)
        || piece.Contains("<think", StringComparison.OrdinalIgnoreCase);

    private static bool ContainsStopMarker(string text, out int cutIndex)
    {
        string[] stops =
        [
            "<turn|>", "<|turn>", "<turn>", "</turn>", "<turn|", "<|turn",
            "<|channel>", "<channel|>", "<channel>", "</channel>", "<|channel", "<channel",
            "<eos>", "<eos", "<bos>", "<think>", "</think>",
            "[W]", "[C]", "[F]", "[Context:",
            "User:", "Model:", "Assistant:",
            "Note:", "Note ", "(Note", "（注", "注:", "注：",
            "Explanation", "Translation:", "Here is", "---"
        ];
        foreach (var s in stops)
        {
            int idx = text.IndexOf(s, StringComparison.OrdinalIgnoreCase);
            if (idx >= 0)
            {
                cutIndex = idx;
                return true;
            }
        }
        cutIndex = -1;
        return false;
    }

    public static bool TryTrimRepetitionLoop(string text, out int cutIndex)
    {
        int len = text.Length;
        int maxUnit = Math.Min(32, len / 2);
        for (int unit = 6; unit <= maxUnit; unit++)
        {
            var tail = text.AsSpan(len - unit, unit);
            var prev = text.AsSpan(len - unit * 2, unit);
            if (tail.SequenceEqual(prev))
            {
                cutIndex = len - unit;
                return true;
            }
        }
        cutIndex = -1;
        return false;
    }

    public static string CleanGeneratedTranslation(string raw)
    {
        if (string.IsNullOrWhiteSpace(raw)) return string.Empty;
        string s = raw.Trim();
        if (ContainsStopMarker(s, out int cutIdx))
            s = s[..cutIdx].Trim();
        s = ControlTagRegex.Replace(s, "").Trim();
        if (s.Length >= 2 && ((s[0] == '"' && s[^1] == '"') || (s[0] == '「' && s[^1] == '」')))
            s = s[1..^1].Trim();
        return s;
    }

    private bool TryGetDeterministicDecision(
        string accumulatedSource,
        string sourceLang,
        ProbeTriggerReason trigger,
        int currentSilenceMs,
        out ProbeDecision decision)
    {
        if (trigger == ProbeTriggerReason.MaxLengthSafety || currentSilenceMs >= 700)
        {
            decision = ProbeDecision.Final;
            return true;
        }

        string trimmed = accumulatedSource.TrimEnd();
        if (trimmed.Length == 0)
        {
            decision = ProbeDecision.Wait;
            return true;
        }

        bool isCjk = SupportedLanguages.Get(sourceLang).IsCjk;
        bool isKo = sourceLang.Equals("ko", StringComparison.OrdinalIgnoreCase);
        int minChars = isCjk
            ? Math.Max(3, Math.Min(_config.Probe.MinCommitChars, 6))
            : isKo ? Math.Max(4, Math.Min(_config.Probe.MinCommitChars, 8)) : Math.Max(10, _config.Probe.MinCommitChars);

        char last = trimmed[^1];
        if (trimmed.Length >= minChars
            && last is '。' or '！' or '？' or '.' or '!' or '?')
        {
            decision = ProbeDecision.Final;
            return true;
        }

        if (trimmed.Length >= minChars
            && last is '、' or '，' or ',' or ';' or '；' or ':' or '：' or '…' or '‥')
        {
            decision = ProbeDecision.Commit;
            return true;
        }

        if (currentSilenceMs < 600 && EndsWithIncompletePhrase(trimmed, sourceLang))
        {
            decision = ProbeDecision.Wait;
            return true;
        }

        if (currentSilenceMs < 600 && trimmed.Length < minChars)
        {
            decision = ProbeDecision.Wait;
            return true;
        }

        decision = ProbeDecision.Wait;
        return false;
    }

    private ProbeDecision DecideAction(
        float pW,
        float pC,
        float pF,
        string accumulatedSource,
        string sourceLang,
        ProbeTriggerReason trigger,
        int currentSilenceMs)
    {
        if (trigger == ProbeTriggerReason.MaxLengthSafety || currentSilenceMs >= 700)
            return ProbeDecision.Final;

        string trimmed = accumulatedSource.TrimEnd();
        if (trimmed.Length == 0)
            return ProbeDecision.Wait;

        bool isCjk = SupportedLanguages.Get(sourceLang).IsCjk;
        bool isKo = sourceLang.Equals("ko", StringComparison.OrdinalIgnoreCase);
        int minChars = isCjk
            ? Math.Max(3, Math.Min(_config.Probe.MinCommitChars, 6))
            : isKo ? Math.Max(4, Math.Min(_config.Probe.MinCommitChars, 8)) : Math.Max(10, _config.Probe.MinCommitChars);

        char last = trimmed[^1];
        if (trimmed.Length >= minChars
            && last is '。' or '！' or '？' or '.' or '!' or '?')
        {
            return ProbeDecision.Final;
        }

        if (trimmed.Length >= minChars
            && last is '、' or '，' or ',' or ';' or '；' or ':' or '：' or '…' or '‥')
        {
            return ProbeDecision.Commit;
        }

        if (currentSilenceMs < 600 && EndsWithIncompletePhrase(trimmed, sourceLang))
            return ProbeDecision.Wait;

        if (currentSilenceMs < 600 && trimmed.Length < minChars)
            return ProbeDecision.Wait;

        if (pF >= _config.Probe.FinalThreshold)
            return ProbeDecision.Final;

        if (trimmed.Length >= minChars
            && (pC + pF) >= _config.Probe.CommitThreshold)
        {
            return ProbeDecision.Commit;
        }

        // CJK / Korean soft safety cap (only reached when EndsWithIncompletePhrase is false)
        if ((isCjk && trimmed.Length >= 36) || (isKo && trimmed.Length >= 42))
            return ProbeDecision.Commit;

        return ProbeDecision.Wait;
    }

    private static readonly HashSet<string> DanglingEnglishWords = new(StringComparer.OrdinalIgnoreCase)
    {
        // Prepositions
        "on", "in", "at", "to", "for", "with", "of", "from", "by", "about", "into", "through", "over", "under", "between", "across",
        // Determiners & possessives
        "the", "a", "an", "this", "that", "these", "those", "my", "our", "your", "their", "his", "her", "its", "some", "any", "each", "own",
        // Conjunctions & subordinators
        "and", "or", "but", "because", "while", "when", "if", "although", "since", "unless", "until", "before", "after", "whether",
        // Pronouns & interrogatives
        "i", "you", "we", "they", "he", "she", "it", "how", "what", "which", "who", "where",
        // Common pre-modifiers, adverbs & compound-noun heads that rarely end a clause
        "so", "quite", "never", "actually", "just", "only", "very", "really", "next", "last", "every",
        "new", "old", "good", "big", "small", "steady",
        "quiet", "quick", "fast", "slow", "long", "short", "high", "low", "great", "best", "first", "second", "third",
        "other", "another", "same", "different", "whole", "full", "main", "major", "minor", "final", "early", "late",
        "current", "recent", "important", "possible", "clear", "simple", "easy", "hard", "special", "specific",
        "local", "global", "public", "private", "personal", "real", "true", "free", "release", "beta", "test", "alpha",
        // Auxiliaries & progressive verbs
        "is", "are", "was", "were", "be", "been", "have", "has", "had", "will", "would", "could", "should", "can", "may", "might",
        "making", "taking", "giving", "using", "trying", "going", "getting", "looking", "working", "planning", "reviewing", "launching", "burning",
        // Transitive verb forms that strongly expect a following object
        "launch", "review", "confirm", "check", "discuss", "update", "build", "create", "make", "made", "take", "give",
        "send", "show", "find", "use", "open", "start", "finish", "complete", "deploy", "publish", "share",
        "explain", "describe", "prepare", "schedule", "plan", "upgrade", "fix", "solve", "improve",
        "add", "remove", "change", "set", "get", "bring", "keep", "put", "tell", "ask", "call", "see", "hear", "feel"
    };

    public static bool EndsWithIncompletePhrase(string text, string sourceLang = "en")
    {
        if (string.IsNullOrWhiteSpace(text)) return true;
        string trimmed = text.TrimEnd();
        if (trimmed.Length == 0) return true;

        char last = trimmed[^1];
        if (last is '。' or '、' or '！' or '？' or '.' or ',' or '!' or '?' or ';' or ':' or '…' or '‥')
            return false;

        // English trailing-word & possessive checks
        if (last is (>= 'a' and <= 'z') or (>= 'A' and <= 'Z') or '\'' or '’')
        {
            int spaceIdx = trimmed.LastIndexOf(' ');
            string lastWord = spaceIdx >= 0 ? trimmed[(spaceIdx + 1)..] : trimmed;
            if (lastWord.EndsWith("'s", StringComparison.OrdinalIgnoreCase)
                || lastWord.EndsWith("’s", StringComparison.OrdinalIgnoreCase)
                || lastWord.EndsWith("s'", StringComparison.OrdinalIgnoreCase)
                || lastWord.EndsWith("s’", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
            return DanglingEnglishWords.Contains(lastWord);
        }

        // Japanese safe clause endings (evaluated before single-char / stem guards)
        if (trimmed.Length >= 6
            && (trimmed.EndsWith("では", StringComparison.Ordinal)
                || trimmed.EndsWith("には", StringComparison.Ordinal)
                || trimmed.EndsWith("とは", StringComparison.Ordinal)
                || trimmed.EndsWith("して", StringComparison.Ordinal)
                || trimmed.EndsWith("いて", StringComparison.Ordinal)
                || trimmed.EndsWith("って", StringComparison.Ordinal)
                || trimmed.EndsWith("おり", StringComparison.Ordinal)
                || trimmed.EndsWith("ので", StringComparison.Ordinal)
                || trimmed.EndsWith("から", StringComparison.Ordinal)
                || trimmed.EndsWith("けど", StringComparison.Ordinal)
                || trimmed.EndsWith("けれど", StringComparison.Ordinal)
                || trimmed.EndsWith("けれども", StringComparison.Ordinal)
                || trimmed.EndsWith("のに", StringComparison.Ordinal)
                || trimmed.EndsWith("なのに", StringComparison.Ordinal)
                || trimmed.EndsWith("ながら", StringComparison.Ordinal)
                || trimmed.EndsWith("ますが", StringComparison.Ordinal)
                || trimmed.EndsWith("ですが", StringComparison.Ordinal)
                || trimmed.EndsWith("んですが", StringComparison.Ordinal)
                || trimmed.EndsWith("んですけど", StringComparison.Ordinal)
                || trimmed.EndsWith("ですか", StringComparison.Ordinal)
                || trimmed.EndsWith("ますか", StringComparison.Ordinal)
                || trimmed.EndsWith("んですか", StringComparison.Ordinal)
                || trimmed.EndsWith("ました", StringComparison.Ordinal)
                || trimmed.EndsWith("でした", StringComparison.Ordinal)
                || trimmed.EndsWith("します", StringComparison.Ordinal)
                || trimmed.EndsWith("います", StringComparison.Ordinal)
                || trimmed.EndsWith("あります", StringComparison.Ordinal)
                || trimmed.EndsWith("できます", StringComparison.Ordinal)
                || trimmed.EndsWith("ましょう", StringComparison.Ordinal)
                || trimmed.EndsWith("ません", StringComparison.Ordinal)
                || trimmed.EndsWith("でしたら", StringComparison.Ordinal)
                || trimmed.EndsWith("なければ", StringComparison.Ordinal)
                || trimmed.EndsWith("ければ", StringComparison.Ordinal)
                || trimmed.EndsWith("すれば", StringComparison.Ordinal)
                || trimmed.EndsWith("できれば", StringComparison.Ordinal)))
        {
            return false;
        }

        // Japanese dangling particles, small tsu (っ), & incomplete grammatical stems
        if (last is 'の' or 'を' or 'へ' or 'や' or 'に' or 'が' or 'は' or 'で' or 'と' or 'も' or 'て' or 'っ' or 'ッ')
            return true;

        if (trimmed.EndsWith("につ", StringComparison.Ordinal)
            || trimmed.EndsWith("にお", StringComparison.Ordinal)
            || trimmed.EndsWith("につい", StringComparison.Ordinal)
            || trimmed.EndsWith("とし", StringComparison.Ordinal)
            || trimmed.EndsWith("なけれ", StringComparison.Ordinal)
            || trimmed.EndsWith("けれ", StringComparison.Ordinal)
            || trimmed.EndsWith("すれ", StringComparison.Ordinal)
            || trimmed.EndsWith("できれ", StringComparison.Ordinal)
            || trimmed.EndsWith("あれ", StringComparison.Ordinal))
        {
            return true;
        }

        // Japanese attributive / auxiliary forms frequently followed by "んですか", "予定です", "と思います", etc.
        if (trimmed.EndsWith("ない", StringComparison.Ordinal)
            || trimmed.EndsWith("ある", StringComparison.Ordinal)
            || trimmed.EndsWith("する", StringComparison.Ordinal)
            || trimmed.EndsWith("いる", StringComparison.Ordinal)
            || trimmed.EndsWith("てる", StringComparison.Ordinal)
            || trimmed.EndsWith("でる", StringComparison.Ordinal)
            || trimmed.EndsWith("なる", StringComparison.Ordinal)
            || trimmed.EndsWith("できる", StringComparison.Ordinal))
        {
            return true;
        }

        // Japanese mid-word kanji stem or katakana noun without particle/ending (e.g. "ちゃんと聞", "アプリ", "リリーススケジュール")
        if (sourceLang.Equals("ja", StringComparison.OrdinalIgnoreCase)
            && ((last is >= '\u4E00' and <= '\u9FFF')
                || (last is >= '\u30A0' and <= '\u30FF')
                || last == 'ー'))
        {
            return true;
        }

        // Chinese dangling structural particles / prepositions / conjunctions
        if (sourceLang.Equals("zh", StringComparison.OrdinalIgnoreCase))
        {
            if (last is '的' or '在' or '把' or '被' or '给' or '向' or '从' or '对' or '和' or '与' or '跟' or '或' or '而' or '但' or '却' or '将' or '会' or '要' or '很')
                return true;
            if (trimmed.EndsWith("正在", StringComparison.Ordinal)
                || trimmed.EndsWith("关于", StringComparison.Ordinal)
                || trimmed.EndsWith("通过", StringComparison.Ordinal)
                || trimmed.EndsWith("因为", StringComparison.Ordinal)
                || trimmed.EndsWith("如果", StringComparison.Ordinal)
                || trimmed.EndsWith("虽然", StringComparison.Ordinal)
                || trimmed.EndsWith("非常", StringComparison.Ordinal))
                return true;
        }

        // Korean dangling determiners / adverbs / conjunctions at word boundary
        if (sourceLang.Equals("ko", StringComparison.OrdinalIgnoreCase))
        {
            int spaceIdx = trimmed.LastIndexOf(' ');
            string lastWord = spaceIdx >= 0 ? trimmed[(spaceIdx + 1)..] : trimmed;
            if (DanglingKoreanWords.Contains(lastWord))
                return true;
        }

        return false;
    }

    private static readonly HashSet<string> DanglingKoreanWords = new(StringComparer.Ordinal)
    {
        "그", "이", "저", "한", "두", "세", "매우", "아주", "정말", "진짜", "너무", "가장", "더", "덜",
        "및", "또는", "그리고", "하지만", "그러나", "그래서", "만약", "만일", "대한", "관한", "통해", "위해"
    };

    public static (float pW, float pC, float pF) Softmax3(float w, float c, float f)
    {
        float max = Math.Max(w, Math.Max(c, f));
        float ew = MathF.Exp(w - max);
        float ec = MathF.Exp(c - max);
        float ef = MathF.Exp(f - max);
        float sum = ew + ec + ef;
        return sum > 0f ? (ew / sum, ec / sum, ef / sum) : (1f, 0f, 0f);
    }

    public string BuildInitialKvPrefix(
        string sourceLangCode,
        string targetLangCode,
        IReadOnlyList<GlossaryEntry> glossary)
    {
        var sb = new StringBuilder();
        sb.Append(_template.FormatSystem(BuildSystemPrompt(sourceLangCode, targetLangCode, glossary)));

        foreach (var (src, tag, tgt) in GetFewShotTurns(sourceLangCode, targetLangCode))
        {
            sb.Append(_template.UserStart).Append(src).Append(_template.TurnEnd);
            sb.Append(_template.AssistantStartNoThink).Append(tag).Append(tgt).Append(_template.TurnEnd);
        }

        return sb.ToString();
    }

    public static IReadOnlyList<(string Source, string Tag, string Target)> GetFewShotTurns(
        string sourceLangCode,
        string targetLangCode)
    {
        string src = SupportedLanguages.Normalize(sourceLangCode, "ja");
        string tgt = SupportedLanguages.Normalize(targetLangCode, SupportedLanguages.Opposite(src));

        if (src == "ja" && tgt == "en")
        {
            return
            [
                ("もしもし聞こえてますか？", "[F]", "Hello, can you hear me?"),
                ("え…お兄さん、", "[C]", "Uh... big brother,"),
                ("クリスマスなのに", "[C]", "even though it's Christmas,"),
                ("一人で家にこもってるんですか…？", "[F]", "are you staying cooped up at home all alone...?"),
                ("本日の会議では、まず飼料を確認して、", "[C]", "In today's meeting, we'll first review the materials,"),
                ("来週テスト版を後悔する予定です。", "[F]", "and we plan to release the test version next week.")
            ];
        }

        if (src == "en" && tgt == "ja")
        {
            return
            [
                ("Hello, can you hear me?", "[F]", "もしもし、聞こえますか？"),
                ("In today's meeting,", "[C]", "本日の会議では、"),
                ("we will first review the release schedule,", "[C]", "まずリリーススケジュールを確認して、"),
                ("and launch the base version next week.", "[F]", "来週ベータ版を公開します。")
            ];
        }

        // Parallel 4-language canonical few-shot covering all 12 directed pairs among JA / EN / ZH / KO,
        // including a subtle source-side ASR homophone slip on the final line.
        static (string Greet, string Clause1, string Clause2, string Clause3Src, string Clause3Tgt) Lines(string lang) => lang switch
        {
            "ja" => (
                "もしもし、聞こえますか？",
                "本日の会議では、",
                "まず新しい製品の資料を確認して、",
                "来週テスト版を後悔する予定です。",
                "来週テスト版を公開する予定です。"),
            "zh" => (
                "喂，能听见我说话吗？",
                "在今天的会议上，",
                "我们首先确认一下新产品的发布日程，",
                "下周计划在测试环境发步版本。",
                "下周计划在测试环境发布版本。"),
            "ko" => (
                "여보세요, 제 목소리 들리시나요?",
                "오늘 회의에서는,",
                "먼저 신제품 출시 일정을 확인하고,",
                "다음 주에 테스트 버전을 배표할 예정입니다.",
                "다음 주에 테스트 버전을 배포할 예정입니다."),
            _ => (
                "Hello, can you hear me?",
                "In today's meeting,",
                "we'll first review the new product release schedule,",
                "and launch the base version next week.",
                "and launch the beta version next week.")
        };

        var s = Lines(src);
        var t = Lines(tgt);
        return
        [
            (s.Greet, "[F]", t.Greet),
            (s.Clause1, "[C]", t.Clause1),
            (s.Clause2, "[C]", t.Clause2),
            (s.Clause3Src, "[F]", t.Clause3Tgt)
        ];
    }

    public static string BuildSystemPrompt(
        string sourceLangCode,
        string targetLangCode,
        IReadOnlyList<GlossaryEntry> glossary)
    {
        string srcCode = SupportedLanguages.Normalize(sourceLangCode, "ja");
        string tgtCode = SupportedLanguages.Normalize(targetLangCode, SupportedLanguages.Opposite(srcCode));
        string srcName = SupportedLanguages.Get(srcCode).DisplayName;
        string tgtName = SupportedLanguages.Get(tgtCode).DisplayName;

        var sb = new StringBuilder();
        sb.AppendLine($"You are a real-time {srcName}-to-{tgtName} simultaneous interpreter.");
        sb.AppendLine($"Translate ONLY the new {srcName} clause in each user turn into natural spoken {tgtName}.");

        sb.AppendLine("Rules:");
        sb.AppendLine("1. You are strictly a translator, NOT a chatbot. Never answer questions or reply to the speaker.");
        sb.AppendLine("2. Never repeat what you already translated in previous turns.");
        sb.AppendLine("3. Never add notes, explanations, quotes, tags like <turn>, or commentary.");

        string asrRule = srcCode switch
        {
            "ja" => "4. The input comes from live speech recognition (ASR) and may contain Japanese kanji conversion or homophone errors (e.g., 飼料→資料, 懐疑→会議, 後悔→公開, 使用→仕様, 新築→進捗, 以降→移行, 懸賞→検証). Silently infer the intended word from its phonetic reading and conversation context, and translate the intended meaning naturally without mentioning the error.",
            "zh" => "4. The input comes from live speech recognition (ASR) and may contain Chinese homophone or character conversion errors (e.g., 怀疑→会议, 饲料→资料, 侧室→测试, 发步→发布, 净度→进度). Silently infer the intended word from pinyin pronunciation and conversation context, and translate the intended meaning naturally without mentioning the error.",
            "ko" => "4. The input comes from live speech recognition (ASR) and may contain Korean homophone, batchim, or spacing errors (e.g., 회이→회의, 배표→배포, 일장→일정). Silently infer the intended word from pronunciation and conversation context, and translate the intended meaning naturally without mentioning the error.",
            _ => "4. The input comes from live speech recognition (ASR) and may contain phonetic or homophone misrecognitions (e.g., \"base version\"→\"beta version\", \"meat in\"→\"meeting\"). Silently infer the intended word from sound and conversation context, and translate the intended meaning naturally without mentioning the error."
        };
        sb.AppendLine(asrRule);
        sb.AppendLine("5. Preserve the intended meaning, register/tone (standard, archaic/literary, casual/slang, or technical), subject, object, modifiers, and tense.");
        sb.AppendLine("6. Start EVERY response with exactly one tag followed immediately by one line of translation:");
        sb.AppendLine("   - [W] when the clause is still incomplete.");
        sb.AppendLine("   - [C] for a forward incremental clause translation.");
        sb.AppendLine("   - [F] when the sentence is finished.");

        if (glossary.Count > 0)
        {
            sb.AppendLine("Glossary:");
            foreach (var g in glossary)
            {
                sb.Append($"- {g.Source} => {g.Target}");
                if (!string.IsNullOrWhiteSpace(g.Note))
                    sb.Append($" ({g.Note})");
                sb.AppendLine();
            }
        }

        return sb.ToString().TrimEnd();
    }

    private sealed class SlotState(int seqId)
    {
        public int SeqId { get; } = seqId;
        public string SourceLang { get; set; } = "ja";
        public string TargetLang { get; set; } = "en";
        public int SystemEndPos { get; set; }
        public int TurnStartPos { get; set; }
        public int CurrentPos { get; set; }
        public bool InUserTurn { get; set; }
        public long LastActivityMs { get; set; }
        public string? PendingPartnerContext { get; set; }
        public StringBuilder AccumulatedSource { get; } = new();
        public ProbeScheduler Scheduler { get; } = new();
        public List<TurnPair> RecentTurns { get; } = [];
        public TranslationWhiteboard Whiteboard { get; } = new(seqId);

        public void ResetTurn()
        {
            InUserTurn = false;
            AccumulatedSource.Clear();
        }
    }
}

public sealed record ChatTemplateTokens(
    string SystemStart,
    string UserStart,
    string AssistantStartNoThink,
    string TurnEnd)
{
    public string FormatSystem(string content) => $"{SystemStart}{content}{TurnEnd}";

    public static readonly ChatTemplateTokens Gemma4 = new(
        SystemStart: "<|turn>system\n",
        UserStart: "<|turn>user\n",
        AssistantStartNoThink: "<|turn>model\n<|channel>thought\n<channel|>",
        TurnEnd: "<turn|>\n");
}
