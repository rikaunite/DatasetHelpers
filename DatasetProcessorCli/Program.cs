using DatasetProcessorCli.Commands;

using System.CommandLine;
using System.Reflection;
using System.Runtime.InteropServices;

namespace DatasetProcessorCli;

internal static class Program
{
    public static async Task<int> Main(string[] args)
    {
        NativeLibrary.SetDllImportResolver(Assembly.Load("Microsoft.ML.OnnxRuntime"), OnnxRuntimeImportResolver);

        RootCommand rootCommand = new("Dataset Processor CLI - tag generation and processing pipeline tools.");
        rootCommand.Subcommands.Add(GenerateTagsCommand.Create());
        rootCommand.Subcommands.Add(ProcessTagsCommand.Create());

        using CancellationTokenSource cts = new();
        Console.CancelKeyPress += (_, eventArgs) =>
        {
            eventArgs.Cancel = true;
            cts.Cancel();
        };

        return await rootCommand.Parse(args).InvokeAsync(cancellationToken: cts.Token);
    }

    private static IntPtr OnnxRuntimeImportResolver(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (libraryName != "onnxruntime")
        {
            return IntPtr.Zero;
        }

        string libFileName;
        if (RuntimeInformation.IsOSPlatform(OSPlatform.Windows))
        {
            libFileName = "onnxruntime.dll";
        }
        else if (RuntimeInformation.IsOSPlatform(OSPlatform.Linux))
        {
            libFileName = "libonnxruntime.so";
        }
        else
        {
            libFileName = "libonnxruntime.dylib";
        }

        NativeLibrary.TryLoad(Path.Combine(AppContext.BaseDirectory, libFileName), out IntPtr libHandle);
        return libHandle;
    }
}
