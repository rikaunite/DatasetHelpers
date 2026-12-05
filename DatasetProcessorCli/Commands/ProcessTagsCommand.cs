using SmartData.Lib.Helpers;
using SmartData.Lib.Interfaces;
using SmartData.Lib.Services;

using System.CommandLine;
using System.Diagnostics;

namespace DatasetProcessorCli.Commands;

internal static class ProcessTagsCommand
{
    public static Command Create()
    {
        Option<string> inputOption = new("--input", "-i")
        {
            Description = "Input directory containing .txt tag files (and images when renaming).",
            Required = true
        };

        Option<string?> addOption = new("--add")
        {
            Description = "Comma-separated tags to add to the beginning of each .txt file."
        };

        Option<string?> emphasizeOption = new("--emphasize")
        {
            Description = "Comma-separated tags to emphasize by moving them to the beginning if present."
        };

        Option<string?> removeOption = new("--remove")
        {
            Description = "Comma-separated tags to remove from each .txt file."
        };

        Option<string?> replaceFromOption = new("--replace-from")
        {
            Description = "Comma-separated tags to be replaced (must match the count of --replace-to)."
        };

        Option<string?> replaceToOption = new("--replace-to")
        {
            Description = "Comma-separated replacement tags (must match the count of --replace-from)."
        };

        Option<bool> randomizeOption = new("--randomize")
        {
            Description = "Randomize tag order in each .txt file.",
            DefaultValueFactory = _ => false
        };

        Option<bool> renameOption = new("--rename")
        {
            Description = "Rename images and matching .txt files to ascending numbers.",
            DefaultValueFactory = _ => false
        };

        Option<int> startNumberOption = new("--start-number")
        {
            Description = "Starting number for --rename (must be >= 1).",
            DefaultValueFactory = _ => 1
        };

        Option<bool> consolidateOption = new("--consolidate")
        {
            Description = "Consolidate similar tags (experimental; logs potential outliers to logs/).",
            DefaultValueFactory = _ => false
        };

        Option<bool> redundancyRemovalOption = new("--redundancy-removal")
        {
            Description = "Apply redundancy removal to tags in all .txt files.",
            DefaultValueFactory = _ => false
        };

        Option<bool> frequencyOption = new("--frequency")
        {
            Description = "Calculate and print tag frequencies (tag=count, descending) to stdout.",
            DefaultValueFactory = _ => false
        };

        Option<bool> quietOption = new("--quiet", "-q")
        {
            Description = "Suppress progress and status output (--frequency output still prints to stdout).",
            DefaultValueFactory = _ => false
        };

        Command command = new("process-tags", "Process, edit, clean, rename, or analyze .txt tag files in a folder.");
        command.Options.Add(inputOption);
        command.Options.Add(addOption);
        command.Options.Add(emphasizeOption);
        command.Options.Add(removeOption);
        command.Options.Add(replaceFromOption);
        command.Options.Add(replaceToOption);
        command.Options.Add(randomizeOption);
        command.Options.Add(renameOption);
        command.Options.Add(startNumberOption);
        command.Options.Add(consolidateOption);
        command.Options.Add(redundancyRemovalOption);
        command.Options.Add(frequencyOption);
        command.Options.Add(quietOption);

        command.SetAction(async (parseResult, cancellationToken) =>
        {
            string input = parseResult.GetValue(inputOption)!;
            string? add = parseResult.GetValue(addOption);
            string? emphasize = parseResult.GetValue(emphasizeOption);
            string? remove = parseResult.GetValue(removeOption);
            string? replaceFrom = parseResult.GetValue(replaceFromOption);
            string? replaceTo = parseResult.GetValue(replaceToOption);
            bool randomize = parseResult.GetValue(randomizeOption);
            bool rename = parseResult.GetValue(renameOption);
            int startNumber = parseResult.GetValue(startNumberOption);
            bool consolidate = parseResult.GetValue(consolidateOption);
            bool redundancyRemoval = parseResult.GetValue(redundancyRemovalOption);
            bool frequency = parseResult.GetValue(frequencyOption);
            bool quiet = parseResult.GetValue(quietOption);

            return await ExecuteAsync(
                input,
                add,
                emphasize,
                remove,
                replaceFrom,
                replaceTo,
                randomize,
                rename,
                startNumber,
                consolidate,
                redundancyRemoval,
                frequency,
                quiet,
                cancellationToken);
        });

        return command;
    }

    private static async Task<int> ExecuteAsync(
        string input,
        string? add,
        string? emphasize,
        string? remove,
        string? replaceFrom,
        string? replaceTo,
        bool randomize,
        bool rename,
        int startNumber,
        bool consolidate,
        bool redundancyRemoval,
        bool frequency,
        bool quiet,
        CancellationToken cancellationToken)
    {
        if (!Directory.Exists(input))
        {
            Console.Error.WriteLine($"Error: Input directory does not exist: {input}");
            return 1;
        }

        if (startNumber < 1)
        {
            Console.Error.WriteLine($"Error: --start-number must be >= 1 (got {startNumber}).");
            return 1;
        }

        bool hasReplaceFrom = !string.IsNullOrWhiteSpace(replaceFrom);
        bool hasReplaceTo = !string.IsNullOrWhiteSpace(replaceTo);
        if (hasReplaceFrom != hasReplaceTo)
        {
            Console.Error.WriteLine("Error: --replace-from and --replace-to must be specified together.");
            return 1;
        }

        if (hasReplaceFrom && hasReplaceTo)
        {
            int fromCount = Utilities.ParseAndCleanTags(replaceFrom!).Length;
            int toCount = Utilities.ParseAndCleanTags(replaceTo!).Length;
            if (fromCount != toCount)
            {
                Console.Error.WriteLine($"Error: --replace-from ({fromCount} tag(s)) and --replace-to ({toCount} tag(s)) must have the same number of tags.");
                return 1;
            }
        }

        bool hasTagEdits = !string.IsNullOrWhiteSpace(add) ||
                           !string.IsNullOrWhiteSpace(emphasize) ||
                           !string.IsNullOrWhiteSpace(remove);

        if (!hasTagEdits && !hasReplaceTo && !randomize && !rename && !consolidate && !redundancyRemoval && !frequency)
        {
            Console.Error.WriteLine("Error: No processing operations specified. Use --help to see available options.");
            return 1;
        }

        string inputPath = Path.GetFullPath(input);
        TextWriter statusOutput = frequency ? Console.Error : Console.Out;

        CliLoggerService logger = new CliLoggerService(statusOutput, quiet);
        TagProcessorService tagProcessor = new TagProcessorService();
        FileManagerService fileManager = new FileManagerService();

        using CancellationTokenRegistration cancelRegistration = cancellationToken.Register(() =>
        {
            tagProcessor.CancelCurrentTask();
            fileManager.CancelCurrentTask();
        });

        Stopwatch stopwatch = Stopwatch.StartNew();

        try
        {
            if (hasTagEdits)
            {
                using ConsoleProgressReporter progress = new ConsoleProgressReporter(tagProcessor, "Process tags", statusOutput, quiet);
                await tagProcessor.ProcessAllTagFiles(inputPath, add ?? string.Empty, emphasize ?? string.Empty, remove ?? string.Empty);
            }

            if (randomize)
            {
                using ConsoleProgressReporter progress = new ConsoleProgressReporter(tagProcessor, "Randomize tags", statusOutput, quiet);
                await tagProcessor.RandomizeTagsOfFiles(inputPath);
            }

            if (rename)
            {
                try
                {
                    using ConsoleProgressReporter progress = new ConsoleProgressReporter(fileManager, "Rename files", statusOutput, quiet);
                    await fileManager.RenameAllToCrescentAsync(inputPath, startNumber);
                }
                catch (IOException)
                {
                    Console.Error.WriteLine("Warning: Images and tag files are already named in ascending order.");
                }
            }

            if (consolidate)
            {
                using ConsoleProgressReporter progress = new ConsoleProgressReporter(tagProcessor, "Consolidate tags", statusOutput, quiet);
                await tagProcessor.ConsolidateTagsAndLogEdgeCases(inputPath, logger);
            }

            if (redundancyRemoval)
            {
                using ConsoleProgressReporter progress = new ConsoleProgressReporter(tagProcessor, "Redundancy removal", statusOutput, quiet);
                await tagProcessor.ApplyRedundancyRemovalToFiles(inputPath);
            }

            if (hasReplaceTo)
            {
                using ConsoleProgressReporter progress = new ConsoleProgressReporter(tagProcessor, "Replace tags", statusOutput, quiet);
                await tagProcessor.ProcessTagsReplacement(inputPath, replaceFrom!, replaceTo!);
            }

            if (frequency)
            {
                string summary = tagProcessor.CalculateListOfMostFrequentTags(inputPath);
                Console.Out.Write(summary);
            }

            stopwatch.Stop();
            if (!quiet)
            {
                statusOutput.WriteLine($"Done in {stopwatch.Elapsed:hh\\:mm\\:ss\\.fff}.");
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
    }
}
