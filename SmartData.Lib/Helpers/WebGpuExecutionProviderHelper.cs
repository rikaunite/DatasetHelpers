using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.EP.WebGpu;

namespace SmartData.Lib.Helpers;

internal static class WebGpuExecutionProviderHelper
{
    private static readonly object _webGpuLock = new object();
    private static volatile bool _webGpuRegistered = false;
    private static readonly Dictionary<string, string> _emptyProviderOptions = [];

    internal static bool TryAppendWebGpu(SessionOptions options)
    {
        try
        {
            OrtEnv env = OrtEnv.Instance();
            string epName = WebGpuEp.GetEpName();

            if (!_webGpuRegistered)
            {
                lock (_webGpuLock)
                {
                    if (!_webGpuRegistered)
                    {
                        string libPath = WebGpuEp.GetLibraryPath();
                        if (!string.IsNullOrEmpty(libPath) && File.Exists(libPath))
                        {
                            var existingDevices = env.GetEpDevices();
                            bool alreadyRegistered = false;
                            for (int i = 0; i < existingDevices.Count; i++)
                            {
                                if (string.Equals(existingDevices[i].EpName, epName, StringComparison.Ordinal))
                                {
                                    alreadyRegistered = true;
                                    break;
                                }
                            }

                            if (!alreadyRegistered)
                            {
                                env.RegisterExecutionProviderLibrary("webgpu_ep", libPath);
                            }
                            _webGpuRegistered = true;
                        }
                    }
                }
            }

            if (!_webGpuRegistered)
            {
                return false;
            }

            var devices = env.GetEpDevices();
            OrtEpDevice? webGpuDevice = null;
            for (int i = 0; i < devices.Count; i++)
            {
                if (string.Equals(devices[i].EpName, epName, StringComparison.Ordinal))
                {
                    webGpuDevice = devices[i];
                    break;
                }
            }

            if (webGpuDevice is null)
            {
                return false;
            }

            options.AppendExecutionProvider(env, [webGpuDevice], _emptyProviderOptions);
            return true;
        }
        catch (Exception)
        {
            return false;
        }
    }
}
