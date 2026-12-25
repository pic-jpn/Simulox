using System.Text.Json;
using System.Text.Json.Serialization;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;
using NAudio.Wave;
using Simulox.Core.Audio;
using Simulox.Core.Config;
using Simulox.Core.Models;
using Simulox.Core.Tts;

namespace Simulox.App;

public partial class Form1 : Form
{
    private readonly WebView2 _webView = new() { Dock = DockStyle.Fill };
    private readonly string _configPath;
    private readonly string _logPath;
    private readonly SimuloxConfig _config;
    private readonly HardwareProfile _hardware;
    private readonly VoiceProfileStore _voiceStore;
    private readonly ModelDownloader _downloader;
    private readonly SimuloxSessionOrchestrator _orchestrator;
    private readonly Dictionary<string, CancellationTokenSource> _activeDownloads = new();

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.CamelCase,
        Converters = { new JsonStringEnumConverter(JsonNamingPolicy.CamelCase) }
    };

    public Form1()
    {
        InitializeComponent();
        Text = "Simulox — Local Simultaneous Interpreter";
        Width = 1280;
        Height = 820;
        MinimumSize = new Size(960, 640);

        string appDataDir = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "Simulox");
        _configPath = Path.Combine(appDataDir, "config.json");
        _logPath = Path.Combine(appDataDir, "simulox.log");
        Directory.CreateDirectory(appDataDir);
        _config = SimuloxConfig.LoadOrDefault(_configPath);
        _hardware = HardwareProfiler.Detect();
        _voiceStore = new VoiceProfileStore(Path.Combine(appDataDir, "voices"));
        _downloader = new ModelDownloader(Path.Combine(appDataDir, "models"));

        if (!File.Exists(_configPath))
        {
            _config.Threads = _hardware.RecommendedThreads;
            _config.GpuLayers = _hardware.RecommendedTier == HardwareTier.CpuOnly ? 0 : 99;
            _config.Save(_configPath);
        }

        _orchestrator = new SimuloxSessionOrchestrator(_config, _voiceStore);
        WireOrchestratorEvents();

        Application.ThreadException += (_, exArgs) => ReportError("UI Thread Error", exArgs.Exception);
        TaskScheduler.UnobservedTaskException += (_, exArgs) =>
        {
            ReportError("Background Task Error", exArgs.Exception);
            exArgs.SetObserved();
        };

        Controls.Add(_webView);
        Load += OnFormLoad;
        FormClosing += (_, _) => _orchestrator.Dispose();
    }

    private void WireOrchestratorEvents()
    {
        _orchestrator.OnStatusChanged += status =>
            PostEvent("session_status", status);

        _orchestrator.OnAudioLevel += (ch, rms) =>
            PostEvent("audio_level", new { channelId = ch, rms });

        _orchestrator.OnProbe += (seqId, p) =>
            PostEvent("probe", new
            {
                seqId,
                decision = p.Decision.ToString().ToLowerInvariant(),
                pW = p.ProbWait,
                pC = p.ProbCommit,
                pF = p.ProbFinal
            });

        _orchestrator.OnAsrUpdate += upd =>
            PostEvent("asr_update", new
            {
                channelId = upd.ChannelId,
                committed = upd.CommittedDelta,
                pending = upd.PendingHypothesis
            });

        _orchestrator.OnTranslationReady += (trans, timings) =>
            PostEvent("translation", new
            {
                seqId = trans.SeqId,
                decision = trans.Decision.ToString().ToLowerInvariant(),
                source = trans.SourceChunk,
                text = trans.TranslatedText,
                timings,
                probeMs = trans.ProbeMs,
                genMs = trans.GenerateMs
            });

        _orchestrator.OnWordHighlight += (seqId, wordIndex) =>
            PostEvent("word_highlight", new { seqId, wordIndex });

        _orchestrator.OnWhiteboardUpdated += wb =>
            PostEvent("whiteboard", wb);

        _orchestrator.OnError += msg =>
            ReportError("Session Error", msg);
    }

    private void ReportError(string title, Exception ex) =>
        ReportError(title, $"{ex.Message}");

    private void ReportError(string title, string message)
    {
        try
        {
            File.AppendAllText(_logPath, $"[{DateTime.Now:yyyy-MM-dd HH:mm:ss}] [{title}] {message}{Environment.NewLine}");
        }
        catch { }

        PostEvent("error", new { title, message });
    }

    private async void OnFormLoad(object? sender, EventArgs e)
    {
        await _webView.EnsureCoreWebView2Async();
        _webView.CoreWebView2.Settings.AreDefaultContextMenusEnabled = false;
        _webView.CoreWebView2.WebMessageReceived += OnWebMessageReceived;

        string uiDir = Path.Combine(AppContext.BaseDirectory, "ui");
        _webView.CoreWebView2.SetVirtualHostNameToFolderMapping(
            "simulox.local",
            uiDir,
            CoreWebView2HostResourceAccessKind.Allow);

        _webView.CoreWebView2.Navigate("https://simulox.local/index.html");
    }

    private void OnWebMessageReceived(object? sender, CoreWebView2WebMessageReceivedEventArgs e)
    {
        try
        {
            using var doc = JsonDocument.Parse(e.WebMessageAsJson);
            var root = doc.RootElement;
            string type = root.GetProperty("type").GetString() ?? "";

            switch (type)
            {
                case "init":
                    SendBootstrapState();
                    break;

                case "start_session":
                    PostEvent("session_status", new { isRunning = false, message = "Loading models..." });
                    _ = Task.Run(() => _orchestrator.Start());
                    break;

                case "stop_session":
                    _ = Task.Run(() => _orchestrator.Stop());
                    break;

                case "set_ducking":
                    int pct = root.GetProperty("percent").GetInt32();
                    _config.Audio.OriginalAudioDuckingPercent = pct;
                    _orchestrator.SetDuckingPercent(pct);
                    _config.Save(_configPath);
                    break;

                case "update_config":
                    if (root.TryGetProperty("config", out var cfgEl))
                    {
                        var updated = JsonSerializer.Deserialize<SimuloxConfig>(cfgEl.GetRawText(), JsonOpts);
                        if (updated is not null)
                        {
                            CopyConfig(updated, _config);
                            _config.Save(_configPath);
                            _orchestrator.SetDuckingPercent(_config.Audio.OriginalAudioDuckingPercent);
                            _orchestrator.UpdateLlmThreads(_config.Threads.LlmThreads, _config.Threads.LlmBatchThreads);
                            PostEvent("config_saved", new { ok = true });
                        }
                    }
                    break;

                case "browse_path":
                    HandleBrowsePath(root.GetProperty("target").GetString() ?? "");
                    break;

                case "download_model":
                    HandleDownloadModel(root.GetProperty("modelId").GetString() ?? "");
                    break;

                case "cancel_download":
                    HandleCancelDownload(root.GetProperty("modelId").GetString() ?? "");
                    break;

                case "register_voice_wav":
                    HandleRegisterVoiceWav(
                        root.GetProperty("name").GetString() ?? "Custom Voice",
                        root.GetProperty("language").GetString() ?? _config.MyLanguage);
                    break;

                case "delete_voice_profile":
                    if (_voiceStore.DeleteProfile(root.GetProperty("id").GetString() ?? ""))
                        PostEvent("voice_profiles", _voiceStore.Profiles);
                    break;

                case "refresh_devices":
                    PostEvent("devices", AudioDeviceCatalog.Enumerate());
                    break;

                case "refresh_models":
                    SendInstalledModelsState();
                    break;

                case "demo_simulate":
                    _ = RunDryRunDemoAsync();
                    break;
            }
        }
        catch (Exception ex)
        {
            ReportError("Action Error", ex);
        }
    }

    private void HandleBrowsePath(string target)
    {
        if (target is "asrPath" or "customModelPathFolder")
        {
            using var dlg = new FolderBrowserDialog { Description = "Select model folder" };
            if (dlg.ShowDialog(this) == DialogResult.OK)
                PostEvent("path_selected", new { target = target == "customModelPathFolder" ? "customModelPath" : target, path = dlg.SelectedPath });
            return;
        }

        using var ofd = new OpenFileDialog
        {
            Filter = target is "llmPath" or "ttsPath" or "customModelPath"
                ? "Model Files (*.gguf;*.onnx)|*.gguf;*.onnx|All Files (*.*)|*.*"
                : "All Files (*.*)|*.*"
        };
        if (ofd.ShowDialog(this) == DialogResult.OK)
            PostEvent("path_selected", new { target, path = ofd.FileName });
    }

    private void HandleRegisterVoiceWav(string name, string language)
    {
        using var ofd = new OpenFileDialog { Filter = "WAV Audio (*.wav)|*.wav" };
        if (ofd.ShowDialog(this) != DialogResult.OK) return;

        using var reader = new AudioFileReader(ofd.FileName);
        int sr = reader.WaveFormat.SampleRate;
        int maxSamples = sr * 10 * reader.WaveFormat.Channels;
        var raw = new float[maxSamples];
        int read = reader.Read(raw.AsSpan());
        if (read <= 0) return;

        int ch = Math.Max(1, reader.WaveFormat.Channels);
        int monoLen = read / ch;
        var mono = new float[monoLen];
        for (int i = 0; i < monoLen; i++)
        {
            float sum = 0;
            for (int c = 0; c < ch; c++) sum += raw[i * ch + c];
            mono[i] = sum / ch;
        }

        using var tts = new NeuTtsEngine(_config.Models.NeuTtsDllPath, _config.Models.NeuTtsModelPath, 2);
        var emb = tts.EncodeVoiceReference(mono, sr);
        _voiceStore.RegisterProfile(name, language, emb, ofd.FileName);
        PostEvent("voice_profiles", _voiceStore.Profiles);
    }

    private void HandleDownloadModel(string modelId)
    {
        var item = ModelCatalog.FindById(modelId);
        if (item is null) return;
        if (_activeDownloads.ContainsKey(modelId)) return;

        var cts = new CancellationTokenSource();
        _activeDownloads[modelId] = cts;

        _ = Task.Run(async () =>
        {
            try
            {
                string savedPath = await _downloader.DownloadCatalogItemAsync(
                    item,
                    progress => PostEvent("download_progress", progress),
                    cts.Token);

                // Auto-apply downloaded model to fixed single-stack config
                if (item.Kind == "llm")
                {
                    _config.Models.LlmModelPath = savedPath;
                }
                else if (item.Kind == "asr")
                {
                    _config.Models.AsrModelDir = savedPath;
                    _config.Models.AsrBackend = AsrBackendKind.NemotronStreaming;
                }
                else if (item.Kind == "tts")
                {
                    _config.Models.TtsBackend = TtsBackendKind.Qwen3Tts;
                    _config.Models.NeuTtsModelPath = savedPath;
                }

                _config.NormalizeFixedProfile();
                _config.Save(_configPath);
                PostEvent("model_applied", new { modelId = item.Id, kind = item.Kind, path = savedPath, config = _config });
            }
            catch (OperationCanceledException)
            {
                PostEvent("download_progress", new DownloadProgress(modelId, 0, null, 0, "cancelled"));
            }
            catch (Exception ex)
            {
                ReportError("Model Download Error", ex);
                PostEvent("download_progress", new DownloadProgress(modelId, 0, null, 0, "error", Error: ex.Message));
            }
            finally
            {
                _activeDownloads.Remove(modelId);
                cts.Dispose();
            }
        });
    }

    private void HandleCancelDownload(string modelId)
    {
        if (_activeDownloads.TryGetValue(modelId, out var cts))
            cts.Cancel();
    }

    private Dictionary<string, string> BuildInstalledModelsMap() =>
        ModelCatalog.Items.ToDictionary(m => m.Id, m => _downloader.GetInstalledPath(m) ?? "");

    private void SendInstalledModelsState()
    {
        PostEvent("installed_models", new
        {
            installedModels = BuildInstalledModelsMap(),
            modelsRoot = _downloader.ModelsRoot
        });
    }

    private void SendBootstrapState()
    {
        PostEvent("bootstrap", new
        {
            config = _config,
            hardware = _hardware,
            languages = SupportedLanguages.All,
            devices = AudioDeviceCatalog.Enumerate(),
            catalog = ModelCatalog.Items,
            installedModels = BuildInstalledModelsMap(),
            modelsRoot = _downloader.ModelsRoot,
            voiceProfiles = _voiceStore.Profiles
        });
    }

    private async Task RunDryRunDemoAsync()
    {
        PostEvent("audio_level", new { channelId = 1, rms = 0.62 });
        PostEvent("probe", new { seqId = 1, decision = "wait", pW = 0.84, pC = 0.13, pF = 0.03 });
        PostEvent("asr_update", new { channelId = 1, committed = "Hi everyone,", pending = "thanks for joining today's" });
        await Task.Delay(420);

        PostEvent("audio_level", new { channelId = 1, rms = 0.74 });
        PostEvent("probe", new { seqId = 1, decision = "commit", pW = 0.11, pC = 0.79, pF = 0.10 });
        var partnerTimings1 = new[]
        {
            new WordTiming("皆さん、", 0, 220),
            new WordTiming("本日は", 240, 480),
            new WordTiming("ご参加ありがとう", 500, 920)
        };
        PostEvent("translation", new
        {
            seqId = 1,
            decision = "commit",
            source = "Hi everyone, thanks for joining",
            text = "皆さん、本日はご参加ありがとう",
            timings = partnerTimings1,
            probeMs = 11.4,
            genMs = 76.2
        });
        for (int i = 0; i < partnerTimings1.Length; i++)
        {
            PostEvent("audio_level", new { channelId = 1, rms = 0.58 });
            PostEvent("word_highlight", new { seqId = 1, wordIndex = i });
            await Task.Delay(250);
        }

        PostEvent("asr_update", new { channelId = 1, committed = "Hi everyone, thanks for joining today's release review.", pending = "" });
        PostEvent("probe", new { seqId = 1, decision = "final", pW = 0.03, pC = 0.14, pF = 0.83 });
        var partnerTimings2 = new[]
        {
            new WordTiming("ございます。", 0, 240),
            new WordTiming("本日の", 260, 460),
            new WordTiming("リリースレビューを", 480, 860),
            new WordTiming("始めましょう。", 880, 1220)
        };
        PostEvent("translation", new
        {
            seqId = 1,
            decision = "final",
            source = "Hi everyone, thanks for joining today's release review.",
            text = "ございます。本日のリリースレビューを始めましょう。",
            timings = partnerTimings2,
            probeMs = 10.9,
            genMs = 112.5
        });
        for (int i = 0; i < partnerTimings2.Length; i++)
        {
            PostEvent("word_highlight", new { seqId = 1, wordIndex = i });
            await Task.Delay(230);
        }

        await Task.Delay(500);

        PostEvent("audio_level", new { channelId = 0, rms = 0.68 });
        PostEvent("probe", new { seqId = 0, decision = "wait", pW = 0.82, pC = 0.15, pF = 0.03 });
        PostEvent("asr_update", new { channelId = 0, committed = "本日の会議では、", pending = "新しい製品について" });
        await Task.Delay(450);

        PostEvent("audio_level", new { channelId = 0, rms = 0.78 });
        PostEvent("probe", new { seqId = 0, decision = "commit", pW = 0.12, pC = 0.78, pF = 0.10 });
        var selfTimings1 = new[]
        {
            new WordTiming("In", 0, 140),
            new WordTiming("today's", 160, 420),
            new WordTiming("meeting,", 450, 780)
        };
        PostEvent("translation", new
        {
            seqId = 0,
            decision = "commit",
            source = "本日の会議では、",
            text = "In today's meeting,",
            timings = selfTimings1,
            probeMs = 14.2,
            genMs = 88.5
        });
        for (int i = 0; i < selfTimings1.Length; i++)
        {
            PostEvent("audio_level", new { channelId = 0, rms = 0.64 });
            PostEvent("word_highlight", new { seqId = 0, wordIndex = i });
            await Task.Delay(250);
        }

        PostEvent("asr_update", new { channelId = 0, committed = "本日の会議では、新しい製品のスケジュールを確認します。", pending = "" });
        PostEvent("probe", new { seqId = 0, decision = "final", pW = 0.04, pC = 0.18, pF = 0.78 });
        var selfTimings2 = new[]
        {
            new WordTiming("we", 0, 130),
            new WordTiming("will", 150, 310),
            new WordTiming("review", 330, 580),
            new WordTiming("the", 600, 710),
            new WordTiming("new", 730, 910),
            new WordTiming("product", 930, 1220),
            new WordTiming("schedule.", 1250, 1620)
        };
        PostEvent("translation", new
        {
            seqId = 0,
            decision = "final",
            source = "本日の会議では、新しい製品のスケジュールを確認します。",
            text = "we will review the new product schedule.",
            timings = selfTimings2,
            probeMs = 12.8,
            genMs = 142.0
        });
        for (int i = 0; i < selfTimings2.Length; i++)
        {
            PostEvent("word_highlight", new { seqId = 0, wordIndex = i });
            await Task.Delay(210);
        }
    }

    private void PostEvent(string type, object payload)
    {
        if (IsDisposed || !IsHandleCreated) return;
        string json = JsonSerializer.Serialize(new { type, payload }, JsonOpts);

        void SendOnUiThread()
        {
            if (IsDisposed || _webView.IsDisposed || _webView.CoreWebView2 is null) return;
            _webView.CoreWebView2.PostWebMessageAsJson(json);
        }

        if (InvokeRequired)
            BeginInvoke(SendOnUiThread);
        else
            SendOnUiThread();
    }

    private static void CopyConfig(SimuloxConfig src, SimuloxConfig dst)
    {
        dst.RoutingMode = src.RoutingMode;
        dst.TranslationMode = src.TranslationMode;
        dst.MyLanguage = src.MyLanguage;
        dst.PartnerLanguage = src.PartnerLanguage;
        dst.ContextSize = src.ContextSize;
        dst.GpuLayers = src.GpuLayers;
        dst.KvCacheType = src.KvCacheType;
        dst.Threads = src.Threads;
        dst.Probe = src.Probe;
        dst.Models = src.Models;
        dst.Audio = src.Audio;
        dst.Voices = src.Voices;
        dst.Glossary = src.Glossary;
        dst.CustomModels = src.CustomModels;
    }
}
