using Simulox.Core.Asr;
using Simulox.Core.Config;
using Simulox.Core.Llm;
using Simulox.Core.Models;
using Simulox.Core.Tts;

namespace Simulox.Core.Tests;

public class SimuloxCoreTests
{
    [Fact]
    public void LocalAgreement2_English_CommitsOnlyConfirmedWordBoundaries()
    {
        var stab = new LocalAgreementStabilizer();

        Assert.Equal("", stab.Update("Hello wor"));
        Assert.Equal("Hello ", stab.Update("Hello world today"));
        Assert.Equal("world ", stab.Update("Hello world tomorrow"));
        Assert.Equal("tomorrow.", stab.Flush("Hello world tomorrow."));
    }

    [Fact]
    public void LocalAgreement2_Japanese_CommitsCjkCharactersWithoutRollback()
    {
        var stab = new LocalAgreementStabilizer();

        Assert.Equal("", stab.Update("本日の会", isCjk: true));
        Assert.Equal("本日", stab.Update("本日の会議では", isCjk: true));
        Assert.Equal("の会議では", stab.Update("本日の会議では、新しい", isCjk: true));
        Assert.Equal("、新しい製品です。", stab.Flush("本日の会議では、新しい製品です。"));
    }

    [Fact]
    public void ProbeScheduler_FiresOnPunctuationSilenceOrInterval()
    {
        var cfg = new ProbeConfig { SilenceTriggerMs = 200, IntervalTriggerMs = 700, MaxAccumulatedChars = 120 };
        var sched = new ProbeScheduler();
        sched.Reset(1000);

        Assert.Equal(ProbeTriggerReason.None, sched.Evaluate("hello", 5, 0, 1200, cfg));
        Assert.Equal(ProbeTriggerReason.Punctuation, sched.Evaluate("hello,", 6, 0, 1250, cfg));
        Assert.Equal(ProbeTriggerReason.ShortSilence, sched.Evaluate("world", 11, 220, 1300, cfg));
        Assert.Equal(ProbeTriggerReason.IntervalElapsed, sched.Evaluate("again", 16, 0, 1750, cfg));
    }

    [Fact]
    public void SimultaneousTranslator_UsesOfficialGemma4TemplateWithThinkingOffAndFewShot()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { MyLanguage = "ja", PartnerLanguage = "en" };
        _ = new SimultaneousTranslator(mock, cfg);

        Assert.Contains(mock.TokenizedInputs, t =>
            t.Contains("<|turn>system\n", StringComparison.Ordinal)
            && t.Contains("<|turn>user\n", StringComparison.Ordinal)
            && t.Contains("<|turn>model\n<|channel>thought\n<channel|>", StringComparison.Ordinal)
            && t.Contains("<turn|>\n", StringComparison.Ordinal));
        Assert.DoesNotContain(mock.TokenizedInputs, t => t.Contains("<start_of_turn>", StringComparison.Ordinal));
    }

    [Fact]
    public void SimultaneousTranslator_WaitRollsBackProbeOnly_CommitTranslatesInSimultaneousMode()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { TranslationMode = TranslationMode.Simultaneous, MyLanguage = "ja", PartnerLanguage = "en" };
        var translator = new SimultaneousTranslator(mock, cfg);

        // 1. Wait decision from LLM probe on a non-incomplete phrase: probe suffix must be rolled back via SeqRemove
        mock.NextProbeLogits = [5.0f, 0.1f, 0.0f]; // W dominates
        var waitRes = translator.FeedCommittedAsrText(0, "本日の会議では", currentSilenceMs: 250, nowMs: 1000);
        Assert.Null(waitRes);
        Assert.True(mock.SeqRemoveCalls > 0);

        // 2. Commit decision: generates incremental translation once a complete clause arrives
        mock.NextProbeLogits = [0.1f, 5.0f, 0.1f]; // C dominates
        mock.GeneratedPieces.Enqueue("In today's meeting,");
        var commitRes = translator.FeedCommittedAsrText(0, "予定を確認して、", currentSilenceMs: 250, nowMs: 1300);
        Assert.NotNull(commitRes);
        Assert.Equal(ProbeDecision.Commit, commitRes!.Decision);
        Assert.False(commitRes.IsTurnFinal);
        Assert.Equal("In today's meeting,", commitRes.TranslatedText);
    }

    [Fact]
    public void SimultaneousTranslator_LeadingNewlineAdvancesKvInsteadOfLooping()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { MyLanguage = "ja", PartnerLanguage = "en" };
        var translator = new SimultaneousTranslator(mock, cfg);

        mock.NextProbeLogits = [0.1f, 0.1f, 5.0f]; // F dominates
        mock.GeneratedPieces.Enqueue("\n");
        mock.GeneratedPieces.Enqueue("Hello, can you hear me?");
        mock.GeneratedPieces.Enqueue("\n");

        int decodeBefore = mock.DecodeCalls;
        var res = translator.FeedCommittedAsrText(0, "もしもし聞こえてますか？", currentSilenceMs: 650, nowMs: 1000);
        Assert.NotNull(res);
        Assert.Equal("Hello, can you hear me?", res!.TranslatedText);
        Assert.True(mock.DecodeCalls > decodeBefore + 2);
    }

    [Fact]
    public void SimultaneousTranslator_EmptyGenerationRollsBackInsteadOfPoisoningKv()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { MyLanguage = "ja", PartnerLanguage = "en" };
        var translator = new SimultaneousTranslator(mock, cfg);

        int rmBefore = mock.SeqRemoveCalls;
        mock.NextProbeLogits = [0.1f, 0.1f, 5.0f]; // F dominates, but model emits EOG immediately
        var res = translator.FeedCommittedAsrText(0, "テスト文です。", currentSilenceMs: 650, nowMs: 1000);
        Assert.Null(res);
        Assert.True(mock.SeqRemoveCalls > rmBefore);
    }

    [Fact]
    public void SimultaneousTranslator_HybridModelWithoutPartialRollback_UsesStateSnapshot()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = false, SupportsStateSnapshot = true };
        var cfg = new SimuloxConfig { TranslationMode = TranslationMode.Simultaneous };
        var translator = new SimultaneousTranslator(mock, cfg);

        mock.NextProbeLogits = [5.0f, 0.0f, 0.0f]; // Wait on a probeable phrase
        var res = translator.FeedCommittedAsrText(0, "本日の会議では", currentSilenceMs: 250, nowMs: 1000);
        Assert.Null(res);
        Assert.Equal(1, mock.SaveStateCalls);
        Assert.Equal(1, mock.LoadStateCalls);
    }

    [Fact]
    public void SimultaneousTranslator_IncompletePhrase_WaitsEvenWhenCommitLogitHigh()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { MyLanguage = "en", PartnerLanguage = "ja" };
        var translator = new SimultaneousTranslator(mock, cfg);

        // Dangling preposition must Wait [W] immediately without wasting an LLM probe decode
        int decodesBefore = mock.DecodeCalls;
        int seqRmBefore = mock.SeqRemoveCalls;
        mock.NextProbeLogits = [0.2f, 5.0f, 0.1f];
        var res = translator.FeedCommittedAsrText(0, "Why are we sending kids on", currentSilenceMs: 250, nowMs: 1000);
        Assert.Null(res);
        // Only OpenUserTurn + text tokens should be decoded (no probe suffix decode, no rollback)
        Assert.Equal(decodesBefore + 2, mock.DecodeCalls);
        Assert.Equal(seqRmBefore, mock.SeqRemoveCalls);
    }

    [Fact]
    public void SimultaneousTranslator_PunctuatedClause_UsesSinglePassDirectDecodeWithoutProbe()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { MyLanguage = "ja", PartnerLanguage = "en" };
        var translator = new SimultaneousTranslator(mock, cfg);

        int decodesBefore = mock.DecodeCalls;
        mock.GeneratedPieces.Enqueue("Good morning.");
        var res = translator.FeedCommittedAsrText(0, "おはようございます。", currentSilenceMs: 0, nowMs: 1000);
        Assert.NotNull(res);
        Assert.Equal(ProbeDecision.Final, res!.Decision);
        Assert.Equal(0.0, res.ProbeMs);
        Assert.Equal("Good morning.", res.TranslatedText);
        // OpenUserTurn(1) + sourceText(1) + directFinalPrefix(1) + generatedToken(1) + turnEnd(1) = 5 decodes
        Assert.Equal(decodesBefore + 5, mock.DecodeCalls);
    }

    [Fact]
    public void SimultaneousTranslator_JapaneseNaturalClauseWithoutComma_AllowsProbeCommit()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { MyLanguage = "ja", PartnerLanguage = "en" };
        var translator = new SimultaneousTranslator(mock, cfg);

        mock.NextProbeLogits = [0.1f, 5.0f, 0.1f]; // C dominates
        mock.GeneratedPieces.Enqueue("In today's meeting,");
        var res = translator.FeedCommittedAsrText(0, "本日の会議では", currentSilenceMs: 250, nowMs: 1000);
        Assert.NotNull(res);
        Assert.Equal(ProbeDecision.Commit, res!.Decision);
    }

    [Fact]
    public void CleanGeneratedTranslation_StripsTurnAndControlTagVariants()
    {
        Assert.Equal("Uh... big brother,", SimultaneousTranslator.CleanGeneratedTranslation("Uh... big brother,<turn>"));
        Assert.Equal("Hello there", SimultaneousTranslator.CleanGeneratedTranslation("Hello there</turn>"));
        Assert.Equal("Hello there", SimultaneousTranslator.CleanGeneratedTranslation("Hello there<turn|>"));
        Assert.Equal("Hello there", SimultaneousTranslator.CleanGeneratedTranslation("Hello there<|turn>model"));
        Assert.Equal("Hello there", SimultaneousTranslator.CleanGeneratedTranslation("Hello there<channel|>"));
    }

    [Fact]
    public void TryFindEarlyClauseSplit_SplitsJapaneseColloquialMultiClauseUtterance()
    {
        string input = "え…お兄さん、クリスマスなのに一人で家にこもってアプリ開発してるんですか…？ほかにすること無いんですか…？";
        Assert.True(SimultaneousTranslator.TryFindEarlyClauseSplit(input, "ja", 4, out int splitLen, out bool isFinal));
        Assert.Equal("え…", input[..splitLen]);
        Assert.False(isFinal);

        // Next segment after "え…"
        string rem1 = input[splitLen..];
        Assert.True(SimultaneousTranslator.TryFindEarlyClauseSplit(rem1, "ja", 4, out int splitLen2, out bool isFinal2));
        Assert.Equal("お兄さん、", rem1[..splitLen2]);
        Assert.False(isFinal2);

        // Next segment after "お兄さん、" should split at connector "なのに" or sentence end "…？"
        string rem2 = rem1[splitLen2..];
        Assert.True(SimultaneousTranslator.TryFindEarlyClauseSplit(rem2, "ja", 4, out int splitLen3, out bool isFinal3));
        Assert.EndsWith("…？", rem2[..splitLen3], StringComparison.Ordinal);
        Assert.True(isFinal3);
    }

    [Fact]
    public void FeedAndDrain_EmitsMultipleClausesImmediatelyFromSingleLongInput()
    {
        var mock = new FakeDuplexKvSession { SupportsPartialRollback = true };
        var cfg = new SimuloxConfig { MyLanguage = "ja", PartnerLanguage = "en" };
        var translator = new SimultaneousTranslator(mock, cfg);

        string input = "え…お兄さん、クリスマスなのに一人で家にこもってアプリ開発してるんですか…？ほかにすること無いんですか…？";
        mock.NextProbeLogits = [0.1f, 0.2f, 5.0f]; // F dominates for final segment
        mock.GeneratedPieces.Enqueue("Uh...");
        mock.GeneratedPieces.Enqueue("<EOG>");
        mock.GeneratedPieces.Enqueue("big brother,<turn>");
        mock.GeneratedPieces.Enqueue("<EOG>");
        mock.GeneratedPieces.Enqueue("are you staying cooped up alone on Christmas developing an app...?");
        mock.GeneratedPieces.Enqueue("<EOG>");
        mock.GeneratedPieces.Enqueue("Don't you have anything else to do...?");
        mock.GeneratedPieces.Enqueue("<EOG>");

        var all = new List<TranslationChunkEvent>();
        var first = translator.FeedCommittedAsrText(0, input, currentSilenceMs: 250, nowMs: 1000);
        if (first is not null) all.Add(first);
        all.AddRange(translator.DrainReadyClauses(0, currentSilenceMs: 250, nowMs: 1000));

        Assert.True(all.Count >= 3, $"Expected >=3 incremental clause commits, got {all.Count}");
        Assert.All(all, r => Assert.DoesNotContain("<turn", r.TranslatedText, StringComparison.OrdinalIgnoreCase));
    }

    [Fact]
    public void SimuloxConfig_NormalizeFixedProfile_EnforcesFixedModelsAndJaEnPair()
    {
        var cfg = new SimuloxConfig
        {
            MyLanguage = "fr",
            PartnerLanguage = "de",
            TranslationMode = TranslationMode.Consecutive
        };
        cfg.Models.AsrBackend = AsrBackendKind.SenseVoiceSmall;
        cfg.Models.TtsBackend = TtsBackendKind.WindowsBuiltIn;

        cfg.NormalizeFixedProfile();

        Assert.Equal("ja", cfg.MyLanguage);
        Assert.Equal("en", cfg.PartnerLanguage);
        Assert.Equal(TranslationMode.Simultaneous, cfg.TranslationMode);
        Assert.Equal(AsrBackendKind.NemotronStreaming, cfg.Models.AsrBackend);
        Assert.Equal(TtsBackendKind.Qwen3Tts, cfg.Models.TtsBackend);
        Assert.Equal(4, SupportedLanguages.All.Count);
        Assert.Equal(3, ModelCatalog.Items.Count);

        // Chinese and Korean pairs are preserved cleanly
        cfg.MyLanguage = "zh";
        cfg.PartnerLanguage = "ko";
        cfg.NormalizeFixedProfile();
        Assert.Equal("zh", cfg.MyLanguage);
        Assert.Equal("ko", cfg.PartnerLanguage);
    }

    [Fact]
    public void EndsWithIncompletePhrase_AndEarlySplit_WorkForChineseAndKorean()
    {
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("我们在今天的会议中关于", "zh"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("这是新产品的", "zh"));
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("今天天气很好", "zh"));

        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("오늘 회의에서 정말", "ko"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("새로운 기능을 통해", "ko"));
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("오늘 날씨가 좋습니다", "ko"));

        string zhLong = "我们今天先确认一下产品发布日程但是测试环境还有一点问题需要处理";
        Assert.True(SimultaneousTranslator.TryFindEarlyClauseSplit(zhLong, "zh", 4, out int zhSplit, out bool zhFinal));
        Assert.False(zhFinal);
        Assert.True(zhSplit >= 6 && zhSplit < zhLong.Length);

        string koLong = "오늘 회의에서는 먼저 일정을 확인하고 다음 주에 테스트 버전을 배포할 예정입니다";
        Assert.True(SimultaneousTranslator.TryFindEarlyClauseSplit(koLong, "ko", 4, out int koSplit, out bool koFinal));
        Assert.False(koFinal);
        Assert.True(koSplit >= 7 && koSplit < koLong.Length);

        // Decimal numbers and thousand separators must never trigger an early split
        Assert.False(SimultaneousTranslator.TryFindEarlyClauseSplit("지연 시간을 0.5초 이내로 줄였습니다.", "ko", 4, out _, out _));
        Assert.False(SimultaneousTranslator.TryFindEarlyClauseSplit("Latency dropped to 0.5 seconds with 1,000 samples.", "en", 4, out _, out _));
    }

    [Fact]
    public void AdaptiveSpeechNoiseGate_SuppressesSteadyBgm_PassesSpeech_AndResumesSilence()
    {
        var gate = new Simulox.Core.Audio.AdaptiveSpeechNoiseGate(sampleRate: 16000);
        const int sr = 16000;
        const int chunk = 320; // 20ms

        // 1. Feed 1.2s of steady BGM (bass 110Hz + pad 220Hz/440Hz + light noise, RMS ~0.030)
        var rng = new Random(123);
        int bgmOpenFrames = 0;
        float lastBgmOutRms = 1f;
        for (int f = 0; f < 60; f++)
        {
            var buf = new float[chunk];
            for (int i = 0; i < chunk; i++)
            {
                double t = (f * chunk + i) / (double)sr;
                float bgm = 0.035f * MathF.Sin((float)(2 * Math.PI * 110 * t))
                          + 0.012f * MathF.Sin((float)(2 * Math.PI * 220 * t))
                          + 0.008f * (float)(rng.NextDouble() * 2 - 1);
                buf[i] = bgm;
            }
            var res = gate.ProcessInPlace(buf);
            if (f >= 15 && res.IsSpeechActive) bgmOpenFrames++;
            if (f == 59)
            {
                double sq = 0;
                foreach (var s in buf) sq += s * s;
                lastBgmOutRms = MathF.Sqrt((float)(sq / buf.Length));
            }
        }
        Assert.Equal(0, bgmOpenFrames);
        Assert.True(lastBgmOutRms < 0.002f, $"Expected BGM attenuated to near-silence, got RMS={lastBgmOutRms:F4}");

        // 2. Feed 0.8s of speech-band formants (500Hz + 1200Hz + 2400Hz) on top of the same BGM
        int speechOpenFrames = 0;
        for (int f = 60; f < 100; f++)
        {
            var buf = new float[chunk];
            for (int i = 0; i < chunk; i++)
            {
                double t = (f * chunk + i) / (double)sr;
                float bgm = 0.035f * MathF.Sin((float)(2 * Math.PI * 110 * t))
                          + 0.012f * MathF.Sin((float)(2 * Math.PI * 220 * t))
                          + 0.008f * (float)(rng.NextDouble() * 2 - 1);
                float voice = 0.14f * MathF.Sin((float)(2 * Math.PI * 550 * t))
                            + 0.09f * MathF.Sin((float)(2 * Math.PI * 1350 * t));
                buf[i] = bgm + voice;
            }
            var res = gate.ProcessInPlace(buf);
            if (res.IsSpeechActive) speechOpenFrames++;
        }
        Assert.True(speechOpenFrames >= 35, $"Expected speech frames to open gate, got {speechOpenFrames}/40");

        // 3. Return to BGM-only for 1.0s: gate must close cleanly after hold time so VAD silence triggers
        bool closedAfterHold = false;
        for (int f = 100; f < 150; f++)
        {
            var buf = new float[chunk];
            for (int i = 0; i < chunk; i++)
            {
                double t = (f * chunk + i) / (double)sr;
                float bgm = 0.035f * MathF.Sin((float)(2 * Math.PI * 110 * t))
                          + 0.012f * MathF.Sin((float)(2 * Math.PI * 220 * t))
                          + 0.008f * (float)(rng.NextDouble() * 2 - 1);
                buf[i] = bgm;
            }
            var res = gate.ProcessInPlace(buf);
            if (f >= 130 && !res.IsSpeechActive)
                closedAfterHold = true;
        }
        Assert.True(closedAfterHold, "Gate must close cleanly when returning to BGM-only so ASR silence flush triggers.");
    }

    [Fact]
    public void SimultaneousTranslator_BuildsPromptsAndFewShotForZhAndKoPairs()
    {
        var pairs = new[] { ("zh", "ja"), ("ja", "zh"), ("ko", "ja"), ("ja", "ko"), ("zh", "en"), ("ko", "en") };
        foreach (var (src, tgt) in pairs)
        {
            string prompt = SimultaneousTranslator.BuildSystemPrompt(src, tgt, []);
            Assert.Contains(SupportedLanguages.Get(src).DisplayName, prompt);
            Assert.Contains(SupportedLanguages.Get(tgt).DisplayName, prompt);
            var shots = SimultaneousTranslator.GetFewShotTurns(src, tgt);
            Assert.True(shots.Count >= 4);
        }
    }

    [Fact]
    public void WordTimingSynchronizer_MapsPlaybackMsToActiveWord()
    {
        var timings = new List<WordTiming>
        {
            new("Hello", 0, 200),
            new("world", 250, 500),
            new("today", 550, 900)
        };

        Assert.Equal(0, WordTimingSynchronizer.FindActiveWordIndex(timings, 100));
        Assert.Equal(1, WordTimingSynchronizer.FindActiveWordIndex(timings, 300));
        Assert.Equal(2, WordTimingSynchronizer.FindActiveWordIndex(timings, 700));
    }

    [Fact]
    public void HardwareProfiler_AllocatesSafeThreadBudgetFor8CoreCpuOnly()
    {
        var budget = HardwareProfiler.RecommendThreads(8, HardwareTier.CpuOnly);
        Assert.Equal(4, budget.LlmThreads);
        Assert.Equal(2, budget.AsrThreads);
        Assert.Equal(2, budget.TtsThreads);
    }

    [Fact]
    public void TranslationWhiteboard_TracksUntranslatedAndAlreadyTranslatedWithoutLoss()
    {
        var wb = new TranslationWhiteboard(0);
        wb.AppendUntranslated("本日の会議では、");
        Assert.Equal("本日の会議では、", wb.UntranslatedSource.ToString());

        wb.CommitTranslation("本日の会議では、", "In today's meeting,", isTurnFinal: false);
        Assert.Equal("", wb.UntranslatedSource.ToString());
        Assert.Equal("In today's meeting,", wb.AlreadyTranslated);
    }

    [Fact]
    public void EndsWithIncompletePhrase_GuardsMidWordAndMidPhraseCuts_JaAndEn()
    {
        // Japanese mid-word / dangling stems observed in live audio tests
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("もしもし今そちらの環境で音声はちゃんと聞", "ja"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("問題なけれ", "ja"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("一人で家にこもってアプリ", "ja"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("他にすることない", "ja"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("来週の月曜日にテスト版を公開する", "ja"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("本日は新製品のリリーススケジュール", "ja"));

        // Japanese natural clause endings should be allowed
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("クリスマスなのに", "ja"));
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("開発チームの準備は順調に進んでおり", "ja"));
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("問題なければ", "ja"));
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("確認します", "ja"));

        // English possessive / pre-modifier / transitive verb cuts observed in live audio tests
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("You feel your mission's", "en"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("but it is a quiet", "en"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("Next we will review the release", "en"));
        Assert.True(SimultaneousTranslator.EndsWithIncompletePhrase("and we plan to launch", "en"));

        // English complete clauses should be allowed
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("You enter your living room", "en"));
        Assert.False(SimultaneousTranslator.EndsWithIncompletePhrase("The engineering team is making steady progress", "en"));
    }

    private sealed class FakeDuplexKvSession : IDuplexKvSession
    {
        private readonly Dictionary<int, int> _pos = new() { [0] = 0, [1] = 0 };
        public bool SupportsPartialRollback { get; set; } = true;
        public bool SupportsStateSnapshot { get; set; } = true;
        public int ContextPerSeq => 4096;
        public string ModelArchitecture => "gemma4";

        public float[] NextProbeLogits { get; set; } = [1f, 0f, 0f];
        public Queue<string> GeneratedPieces { get; } = new();
        public List<string> TokenizedInputs { get; } = [];
        public int SeqRemoveCalls { get; private set; }
        public int SaveStateCalls { get; private set; }
        public int LoadStateCalls { get; private set; }
        public int DecodeCalls { get; private set; }

        private int _nextPieceToken = 1000;
        private readonly Dictionary<int, string> _pieceMap = new();

        public int[] Tokenize(string text, bool addSpecial = false, bool parseSpecial = true)
        {
            TokenizedInputs.Add(text);
            return text switch
            {
                "[" => [100],
                "[W" => [100, 1],
                "[C" => [100, 2],
                "[F" => [100, 3],
                "W" => [1],
                "C" => [2],
                "F" => [3],
                _ => Enumerable.Repeat(10, Math.Max(1, text.Length / 3)).ToArray()
            };
        }

        public string TokenToPiece(int tokenId) =>
            _pieceMap.TryGetValue(tokenId, out var s) ? s : "";

        public bool IsEog(int tokenId) => tokenId == 9999;
        public int GetSeqNextPos(int seqId) => _pos[seqId];
        public int GetSeqRemaining(int seqId, int currentPos) => ContextPerSeq - currentPos;

        public int DecodeTokens(int seqId, ReadOnlySpan<int> tokens, int startPos, bool needLastLogit)
        {
            DecodeCalls++;
            _pos[seqId] = startPos + tokens.Length;
            return _pos[seqId];
        }

        public float[] GetLogitsSubset(ReadOnlySpan<int> tokenIds) => NextProbeLogits;

        public bool SeqRemove(int seqId, int p0, int p1)
        {
            SeqRemoveCalls++;
            _pos[seqId] = p0;
            return true;
        }

        public byte[]? SaveSeqState(int seqId)
        {
            SaveStateCalls++;
            return [(byte)_pos[seqId]];
        }

        public bool LoadSeqState(int seqId, ReadOnlySpan<byte> state)
        {
            LoadStateCalls++;
            _pos[seqId] = state[0];
            return true;
        }

        public int SampleNext(int seqId, float temperature, int topK, uint seed)
        {
            if (GeneratedPieces.Count == 0) return 9999;
            string piece = GeneratedPieces.Dequeue();
            if (piece == "<EOG>") return 9999;
            int id = _nextPieceToken++;
            _pieceMap[id] = piece;
            return id;
        }

        public void ResetSampler(int seqId) { }
        public void SetThreads(int nThreads, int nThreadsBatch) { }
        public void Dispose() { }
    }
}
