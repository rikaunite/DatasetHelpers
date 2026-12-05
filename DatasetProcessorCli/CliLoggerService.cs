using SmartData.Lib.Enums;
using SmartData.Lib.Interfaces;

using System.Text;

namespace DatasetProcessorCli;

internal sealed class CliLoggerService : ILoggerService
{
    private readonly object _logLock = new object();
    private readonly TextWriter _output;
    private readonly bool _quiet;

    public string LogsFolder => Path.Combine(AppContext.BaseDirectory, "logs");
    public string LatestLogMessage { get; private set; } = string.Empty;
    public LogMessageColor MessageColor { get; private set; } = LogMessageColor.Informational;

    public event EventHandler<LogMessageColor>? LatestLogChangedEvent;

    public CliLoggerService(TextWriter output, bool quiet)
    {
        _output = output;
        _quiet = quiet;
    }

    public void SetLatestLogMessage(string logMessage, LogMessageColor messageColor, bool playNotificationSound = true)
    {
        LatestLogMessage = logMessage;
        MessageColor = messageColor;
        LatestLogChangedEvent?.Invoke(this, messageColor);

        if (string.IsNullOrWhiteSpace(logMessage))
        {
            return;
        }

        if (messageColor == LogMessageColor.Error)
        {
            Console.Error.WriteLine($"Error: {logMessage}");
        }
        else if (!_quiet)
        {
            _output.WriteLine(logMessage);
        }
    }

    public void SaveExceptionStackTrace(Exception exception)
    {
        SaveExceptionStackTraceInternal(exception);
    }

    public Task SaveExceptionStackTraceAsync(Exception exception)
    {
        return Task.Run(() => SaveExceptionStackTraceInternal(exception));
    }

    public async Task SaveStringBuilderToLogFile(StringBuilder stringBuilder)
    {
        Directory.CreateDirectory(LogsFolder);
        string filePath = Path.Combine(LogsFolder, $"consolidated_tags_log-{DateTime.Now:yyyy-MM-dd_HH-mm-ss}.txt");
        await File.WriteAllTextAsync(filePath, stringBuilder.ToString());
        SetLatestLogMessage($"Saved consolidated tags log to: {filePath}", LogMessageColor.Informational, false);
    }

    private void SaveExceptionStackTraceInternal(Exception exception)
    {
        try
        {
            Directory.CreateDirectory(LogsFolder);
            string filePath = Path.Combine(LogsFolder, $"error_{DateTime.Now:yyyy-MM-dd_HH-mm-ss}.txt");

            StringBuilder stringBuilder = new StringBuilder();
            stringBuilder.AppendLine("Exception Details");
            stringBuilder.AppendLine("=================");
            stringBuilder.AppendLine($"Date and Time: {DateTime.Now:yyyy-MM-dd HH:mm:ss}");
            stringBuilder.AppendLine($"Source: {exception.Source}");
            stringBuilder.AppendLine($"Message: {exception.Message}");
            stringBuilder.AppendLine($"Help Link: {exception.HelpLink}");
            stringBuilder.AppendLine($"HResult: {exception.HResult}");
            stringBuilder.AppendLine();

            if (exception.InnerException != null)
            {
                stringBuilder.AppendLine("Inner Exception Details");
                stringBuilder.AppendLine("======================");
                stringBuilder.AppendLine($"Source: {exception.InnerException.Source}");
                stringBuilder.AppendLine($"Message: {exception.InnerException.Message}");
                stringBuilder.AppendLine($"Help Link: {exception.InnerException.HelpLink}");
                stringBuilder.AppendLine($"HResult: {exception.InnerException.HResult}");
                stringBuilder.AppendLine();
            }

            stringBuilder.AppendLine("Stack Trace");
            stringBuilder.AppendLine("============");
            stringBuilder.AppendLine(exception.StackTrace);
            stringBuilder.AppendLine();

            if (exception.TargetSite != null)
            {
                stringBuilder.AppendLine("Target Site");
                stringBuilder.AppendLine("============");
                stringBuilder.AppendLine($"Declaring Type: {exception.TargetSite.DeclaringType}");
                stringBuilder.AppendLine($"Method Name: {exception.TargetSite.Name}");
                stringBuilder.AppendLine();
            }

            lock (_logLock)
            {
                File.AppendAllText(filePath, stringBuilder.ToString());
            }
        }
        catch
        {
        }
    }
}
