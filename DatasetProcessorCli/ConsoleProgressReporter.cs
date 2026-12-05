using SmartData.Lib.Interfaces;

namespace DatasetProcessorCli;

internal sealed class ConsoleProgressReporter : IDisposable
{
    private readonly INotifyProgress _source;
    private readonly string _label;
    private readonly TextWriter _output;
    private readonly bool _quiet;

    private int _lastReportedPercent = -1;

    public int TotalFiles { get; private set; }
    public int ProcessedFiles { get; private set; }

    public ConsoleProgressReporter(INotifyProgress source, string label, TextWriter output, bool quiet)
    {
        _source = source;
        _label = label;
        _output = output;
        _quiet = quiet;

        _source.TotalFilesChanged += OnTotalFilesChanged;
        _source.ProgressUpdated += OnProgressUpdated;
    }

    private void OnTotalFilesChanged(object? sender, int totalFiles)
    {
        TotalFiles = totalFiles;
        ProcessedFiles = 0;
        _lastReportedPercent = -1;

        if (!_quiet)
        {
            _output.WriteLine($"{_label}: found {totalFiles} file(s).");
        }
    }

    private void OnProgressUpdated(object? sender, EventArgs e)
    {
        ProcessedFiles++;

        if (_quiet || TotalFiles <= 0)
        {
            return;
        }

        int percent = (int)((double)ProcessedFiles / TotalFiles * 100.0);
        bool shouldReport = TotalFiles <= 10 || ProcessedFiles == TotalFiles || percent >= _lastReportedPercent + 10;

        if (shouldReport)
        {
            _lastReportedPercent = percent;
            _output.WriteLine($"{_label}: {ProcessedFiles}/{TotalFiles} ({percent}%)");
        }
    }

    public void Dispose()
    {
        _source.TotalFilesChanged -= OnTotalFilesChanged;
        _source.ProgressUpdated -= OnProgressUpdated;
    }
}
