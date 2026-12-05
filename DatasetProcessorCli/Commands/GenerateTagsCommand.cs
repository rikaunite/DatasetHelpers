using Interfaces.MachineLearning;

using Models.ModelManager;

using SmartData.Lib.Enums;
using SmartData.Lib.Helpers;
using SmartData.Lib.Interfaces;
using SmartData.Lib.Interfaces.MachineLearning;
using SmartData.Lib.Models.ModelManager;
using SmartData.Lib.Services;
using SmartData.Lib.Services.MachineLearning;

using System.CommandLine;
using System.Diagnostics;

namespace DatasetProcessorCli.Commands;

internal static class GenerateTagsCommand
{
    public static Command Create()
    {
        Option<string> inputOption = new("--input", "-i")
        {
            Description = "Input directory containing images.",
            Required = true
        };

        Option<string?> outputOption = new("--output", "-o")
        {
            Description = "Output directory for tagged images and .txt files (defaults to input directory)."
        };

        Option<string> modelOption = new("--model", "-m")
        {
            Description = $"Auto-tagger model ({string.Join(", ", Utilities.GeneratorModelValues)}).",
            DefaultValueFactory = _ => nameof(AvailableModels.WDv3)
        };

        Option<float> thresholdOption = new("--threshold", "-t")
        {
            Description = "Prediction confidence threshold (0.0 to 1.0).",
            DefaultValueFactory = _ => 0.4f
        };

        Option<bool> noRedundancyRemovalOption = new("--no-redundancy-removal")
        {
            Description = "Keep redundant tags instead of applying redundancy removal.",
            DefaultValueFactory = _ => false
        };

        Option<bool> appendOption = new("--append")
        {
            Description = "Append generated tags to existing .txt files.",
            DefaultValueFactory = _ => false
        };

        Option<bool> weightedOption = new("--weighted")
        {
            Description = "Generate weighted captions such as (tag:0.85).",
            DefaultValueFactory = _ => false
        };

        Option<string?> modelsDirOption = new("--models-dir")
        {
            Description = "Directory where ONNX model and tag CSV files are stored or downloaded."
        };

        Option<bool> noDownloadOption = new("--no-download")
        {
            Description = "Fail if required model files are missing instead of downloading them automatically.",
            DefaultValueFactory = _ => false
        };

        Option<bool> quietOption = new("--quiet", "-q")
        {
            Description = "Suppress progress output.",
            DefaultValueFactory = _ => false
        };

        Command command = new("generate-tags", "Generate tags for images in a folder using an ONNX auto-tagger model.");
        command.Options.Add(inputOption);
        command.Options.Add(outputOption);
        command.Options.Add(modelOption);
        command.Options.Add(thresholdOption);
        command.Options.Add(noRedundancyRemovalOption);
        command.Options.Add(appendOption);
        command.Options.Add(weightedOption);
        command.Options.Add(modelsDirOption);
        command.Options.Add(noDownloadOption);
        command.Options.Add(quietOption);

        command.SetAction(async (parseResult, cancellationToken) =>
        {
            string input = parseResult.GetValue(inputOption)!;
            string? output = parseResult.GetValue(outputOption);
            string modelName = parseResult.GetValue(modelOption)!;
            float threshold = parseResult.GetValue(thresholdOption);
            bool noRedundancyRemoval = parseResult.GetValue(noRedundancyRemovalOption);
            bool append = parseResult.GetValue(appendOption);
            bool weighted = parseResult.GetValue(weightedOption);
            string? modelsDir = parseResult.GetValue(modelsDirOption);
            bool noDownload = parseResult.GetValue(noDownloadOption);
            bool quiet = parseResult.GetValue(quietOption);

            return await ExecuteAsync(
                input,
                output,
                modelName,
                threshold,
                noRedundancyRemoval,
                append,
                weighted,
                modelsDir,
                noDownload,
                quiet,
                cancellationToken);
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string input,
        string? output,
        string modelName,
        float threshold,
        bool noRedundancyRemoval,
        bool append,
        bool weighted,
        string? modelsDirOption,
        bool noDownload,
        bool quiet,
        CancellationToken cancellationToken)
    {
        if (!Directory.Exists(input))
        {
            Console.Error.WriteLine($"Error: Input directory does not exist: {input}");
            return 1;
        }

        if (!Enum.TryParse(modelName, ignoreCase: true, out AvailableModels model) ||
            !Utilities.GeneratorModelValues.Contains(model))
        {
            Console.Error.WriteLine($"Error: Invalid model '{modelName}'. Supported models: {string.Join(", ", Utilities.GeneratorModelValues)}");
            return 1;
        }

        if (threshold < 0.0f || threshold > 1.0f)
        {
            Console.Error.WriteLine($"Error: Threshold must be between 0.0 and 1.0 (got {threshold}).");
            return 1;
        }

        string inputPath = Path.GetFullPath(input);
        string outputPath = string.IsNullOrWhiteSpace(output) ? inputPath : Path.GetFullPath(output);
        Directory.CreateDirectory(outputPath);

        string modelsDir = string.IsNullOrWhiteSpace(modelsDirOption)
            ? Path.Combine(AppContext.BaseDirectory, "models")
            : Path.GetFullPath(modelsDirOption);

        CliLoggerService logger = new CliLoggerService(Console.Out, quiet);
        ModelManagerService modelManager = new ModelManagerService(modelsDir);
        modelManager.DownloadMessageEvent += (_, notification) =>
        {
            if (!quiet && !string.IsNullOrWhiteSpace(notification.NotificationMessage))
            {
                Console.Out.WriteLine(notification.NotificationMessage);
            }
        };

        if (modelManager.FileNeedsToBeDownloaded(model))
        {
            if (noDownload)
            {
                Console.Error.WriteLine($"Error: Required model files for '{model}' are missing in '{modelsDir}' and --no-download was specified.");
                return 1;
            }

            await modelManager.DownloadModelFileAsync(model);
        }

        (ModelFileInfo modelFile, ModelFileInfo? csvFile) = ModelRegistry.RequiredFiles[model];
        string modelPath = Path.Combine(modelsDir, modelFile.Filename);
        string csvPath = csvFile != null ? Path.Combine(modelsDir, csvFile.Filename) : string.Empty;

        ImageProcessorService imageProcessor = new ImageProcessorService();
        TagProcessorService tagProcessor = new TagProcessorService();
        IAutoTaggerService autoTagger = CreateAutoTagger(model, imageProcessor, tagProcessor, modelPath, csvPath);
        autoTagger.Threshold = threshold;

        using CancellationTokenRegistration cancelRegistration = cancellationToken.Register(() =>
        {
            (autoTagger as ICancellableService)?.CancelCurrentTask();
        });

        Stopwatch stopwatch = Stopwatch.StartNew();
        using ConsoleProgressReporter progress = new ConsoleProgressReporter((INotifyProgress)autoTagger, $"Generate tags ({model})", Console.Out, quiet);

        try
        {
            if (!noRedundancyRemoval)
            {
                if (append)
                {
                    await autoTagger.GenerateTagsAndAppendToFile(inputPath, outputPath, weighted);
                }
                else
                {
                    await autoTagger.GenerateTags(inputPath, outputPath, weighted);
                }
            }
            else
            {
                await autoTagger.GenerateTagsAndKeepRedundant(inputPath, outputPath, append, weighted);
            }

            stopwatch.Stop();
            if (!quiet)
            {
                Console.Out.WriteLine($"Done. Processed {progress.ProcessedFiles}/{progress.TotalFiles} image(s) in {stopwatch.Elapsed:hh\\:mm\\:ss\\.fff}.");
            }

            return 0;
        }
        catch (OperationCanceledException)
        {
            Console.Error.WriteLine("Operation cancelled.");
            return 130;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine($"Error: {exception.Message}");
            await logger.SaveExceptionStackTraceAsync(exception);
            return 1;
        }
        finally
        {
            (autoTagger as IUnloadModel)?.UnloadAIModel();
        }
    }

    private static IAutoTaggerService CreateAutoTagger(
        AvailableModels model,
        IImageProcessorService imageProcessor,
        ITagProcessorService tagProcessor,
        string modelPath,
        string csvPath)
    {
        return model switch
        {
            AvailableModels.WD14v2 => new WDAutoTaggerService(imageProcessor, tagProcessor, modelPath, csvPath),
            AvailableModels.WDv3 => new WDV3AutoTaggerService(imageProcessor, tagProcessor, modelPath, csvPath),
            AvailableModels.WDv3Large => new WDV3LargeAutoTaggerService(imageProcessor, tagProcessor, modelPath, csvPath),
            AvailableModels.JoyTag => new JoyTagAutoTaggerService(imageProcessor, tagProcessor, modelPath, csvPath),
            _ => throw new ArgumentOutOfRangeException(nameof(model), model, "Unsupported auto-tagger model.")
        };
    }
}
