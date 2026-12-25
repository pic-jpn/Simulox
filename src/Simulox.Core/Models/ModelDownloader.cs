using System.Diagnostics;
using System.Net.Http.Headers;

namespace Simulox.Core.Models;

public sealed record DownloadProgress(
    string ModelId,
    long BytesDownloaded,
    long? TotalBytes,
    double Percent,
    string Status,
    double SpeedMbPerSec = 0,
    string? SavedPath = null,
    string? Error = null);

public sealed class ModelDownloader
{
    private static readonly HttpClient Http = CreateClient();
    private readonly string _modelsRoot;

    public string ModelsRoot => _modelsRoot;

    public ModelDownloader(string modelsRoot)
    {
        _modelsRoot = modelsRoot;
        Directory.CreateDirectory(_modelsRoot);
    }

    private static HttpClient CreateClient()
    {
        var handler = new SocketsHttpHandler
        {
            PooledConnectionLifetime = TimeSpan.FromMinutes(10),
            MaxConnectionsPerServer = 8,
            EnableMultipleHttp2Connections = true,
            AutomaticDecompression = System.Net.DecompressionMethods.None
        };
        var client = new HttpClient(handler) { Timeout = Timeout.InfiniteTimeSpan };
        client.DefaultRequestHeaders.UserAgent.ParseAdd("Simulox/0.1 (+https://github.com/Simulox)");
        return client;
    }

    public string GetModelDirectory(string modelId) => Path.Combine(_modelsRoot, modelId);

    public string? GetInstalledPath(ModelCatalogItem item)
    {
        if (item.ExternalPageOnly || item.Files.Count == 0) return null;
        string dir = GetModelDirectory(item.Id);
        if (!Directory.Exists(dir)) return null;

        bool allExist = item.Files.All(f =>
        {
            string fullPath = Path.Combine(dir, f.FileName.Replace('/', Path.DirectorySeparatorChar));
            return File.Exists(fullPath) && new FileInfo(fullPath).Length > 0;
        });
        if (!allExist) return null;

        return item.SelectDirectoryOnComplete
            ? dir
            : Path.Combine(dir, item.Files[0].FileName);
    }

    public async Task<string> DownloadCatalogItemAsync(
        ModelCatalogItem item,
        Action<DownloadProgress> onProgress,
        CancellationToken ct = default)
    {
        string targetDir = GetModelDirectory(item.Id);
        Directory.CreateDirectory(targetDir);

        onProgress(new DownloadProgress(item.Id, 0, null, 0, "接続中..."));

        int fileCount = item.Files.Count;
        for (int idx = 0; idx < fileCount; idx++)
        {
            var spec = item.Files[idx];
            string destPath = Path.Combine(targetDir, spec.FileName.Replace('/', Path.DirectorySeparatorChar));
            string? destParent = Path.GetDirectoryName(destPath);
            if (!string.IsNullOrEmpty(destParent))
                Directory.CreateDirectory(destParent);
            if (File.Exists(destPath) && new FileInfo(destPath).Length > 0)
            {
                double donePct = ((idx + 1) * 100.0) / fileCount;
                onProgress(new DownloadProgress(item.Id, 0, null, donePct, $"downloading ({idx + 1}/{fileCount})"));
                continue;
            }

            string tmpPath = destPath + ".part";
            await DownloadSingleFileAsync(item.Id, spec.Url, tmpPath, idx, fileCount, onProgress, ct);

            if (File.Exists(destPath)) File.Delete(destPath);
            File.Move(tmpPath, destPath);
        }

        string resolvedPath = item.SelectDirectoryOnComplete
            ? targetDir
            : Path.Combine(targetDir, item.Files[0].FileName);

        onProgress(new DownloadProgress(item.Id, 0, null, 100.0, "completed", 0, resolvedPath));
        return resolvedPath;
    }

    private static async Task DownloadSingleFileAsync(
        string modelId,
        string url,
        string tmpPath,
        int fileIndex,
        int fileCount,
        Action<DownloadProgress> onProgress,
        CancellationToken ct)
    {
        using var headReq = new HttpRequestMessage(HttpMethod.Head, url);
        using var headResp = await Http.SendAsync(headReq, HttpCompletionOption.ResponseHeadersRead, ct);
        headResp.EnsureSuccessStatusCode();

        long? total = headResp.Content.Headers.ContentLength;
        bool acceptsRanges = headResp.Headers.AcceptRanges.Any(r => r.Equals("bytes", StringComparison.OrdinalIgnoreCase));

        if (acceptsRanges && total.HasValue && total.Value >= 16 * 1024 * 1024)
        {
            await DownloadParallelRangesAsync(modelId, url, tmpPath, total.Value, fileIndex, fileCount, onProgress, ct);
            return;
        }

        using var resp = await Http.GetAsync(url, HttpCompletionOption.ResponseHeadersRead, ct);
        resp.EnsureSuccessStatusCode();
        total ??= resp.Content.Headers.ContentLength;

        await using var src = await resp.Content.ReadAsStreamAsync(ct);
        await using var dst = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.None, 262144, useAsync: true);

        var buffer = new byte[131072];
        long downloaded = 0;
        var sw = Stopwatch.StartNew();
        long lastReportMs = 0;
        int read;
        while ((read = await src.ReadAsync(buffer, ct)) > 0)
        {
            await dst.WriteAsync(buffer.AsMemory(0, read), ct);
            downloaded += read;
            long elapsedMs = sw.ElapsedMilliseconds;
            if (elapsedMs - lastReportMs >= 150 || (total.HasValue && downloaded >= total.Value))
            {
                lastReportMs = elapsedMs;
                double fileFrac = total.HasValue && total.Value > 0 ? (double)downloaded / total.Value : 0.0;
                double overallPct = ((fileIndex + fileFrac) * 100.0) / fileCount;
                double speed = elapsedMs > 0 ? (downloaded / 1048576.0) / (elapsedMs / 1000.0) : 0;
                onProgress(new DownloadProgress(modelId, downloaded, total, Math.Min(99.9, overallPct), $"downloading ({fileIndex + 1}/{fileCount})", speed));
            }
        }
    }

    private static async Task DownloadParallelRangesAsync(
        string modelId,
        string url,
        string tmpPath,
        long totalBytes,
        int fileIndex,
        int fileCount,
        Action<DownloadProgress> onProgress,
        CancellationToken ct)
    {
        const int workers = 4;
        long chunkSize = (totalBytes + workers - 1) / workers;
        long totalDownloaded = 0;
        var sw = Stopwatch.StartNew();
        long lastReportMs = 0;
        object reportLock = new();

        using (var prealloc = new FileStream(tmpPath, FileMode.Create, FileAccess.Write, FileShare.ReadWrite))
        {
            prealloc.SetLength(totalBytes);
        }

        var tasks = new Task[workers];
        for (int w = 0; w < workers; w++)
        {
            long start = w * chunkSize;
            long end = Math.Min(totalBytes - 1, start + chunkSize - 1);
            if (start > end)
            {
                tasks[w] = Task.CompletedTask;
                continue;
            }

            tasks[w] = Task.Run(async () =>
            {
                using var req = new HttpRequestMessage(HttpMethod.Get, url);
                req.Headers.Range = new RangeHeaderValue(start, end);
                using var resp = await Http.SendAsync(req, HttpCompletionOption.ResponseHeadersRead, ct);
                resp.EnsureSuccessStatusCode();

                await using var src = await resp.Content.ReadAsStreamAsync(ct);
                await using var dst = new FileStream(tmpPath, FileMode.Open, FileAccess.Write, FileShare.ReadWrite, 262144, useAsync: true);
                dst.Seek(start, SeekOrigin.Begin);

                var buf = new byte[131072];
                int read;
                while ((read = await src.ReadAsync(buf, ct)) > 0)
                {
                    await dst.WriteAsync(buf.AsMemory(0, read), ct);
                    long current = Interlocked.Add(ref totalDownloaded, read);
                    long elapsedMs = sw.ElapsedMilliseconds;
                    bool shouldReport = false;
                    lock (reportLock)
                    {
                        if (elapsedMs - lastReportMs >= 150 || current >= totalBytes)
                        {
                            lastReportMs = elapsedMs;
                            shouldReport = true;
                        }
                    }
                    if (shouldReport)
                    {
                        double fileFrac = (double)current / totalBytes;
                        double overallPct = ((fileIndex + fileFrac) * 100.0) / fileCount;
                        double speed = elapsedMs > 0 ? (current / 1048576.0) / (elapsedMs / 1000.0) : 0;
                        onProgress(new DownloadProgress(modelId, current, totalBytes, Math.Min(99.9, overallPct), $"downloading ({fileIndex + 1}/{fileCount})", speed));
                    }
                }
            }, ct);
        }

        await Task.WhenAll(tasks);
    }
}
