/// @file benchmarks/perf/core/device_cuda.cu
/// @brief Device hooks of a CUDA atv_perf: fingerprint of the visible device,
///        device synchronization between samples, the cudaProfilerStart/Stop
///        capture window and NVTX sample ranges (header-only nvtx3).
#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <nvml.h>
#include <nvtx3/nvToolsExt.h>

#include <chrono>
#include <cstdio>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>

#include "perf.h"

namespace atv_perf::device
{
namespace
{
void check(cudaError_t e, const char* what)
{
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

/// Whether the build carries SASS for compute capability @p cc (e.g. 80):
/// an entry "80", "80-real" or "80a" of CMAKE_CUDA_ARCHITECTURES. null when
/// the list is symbolic (native, all, all-major).
std::string_view sass_embedded(std::string_view archs, int cc)
{
    bool any = false;
    bool found = false;
    std::size_t start = 0;
    while (start < archs.size())
    {
        auto end = archs.find(';', start);
        if (end == std::string_view::npos)
            end = archs.size();
        const auto item = archs.substr(start, end - start);
        start = end + 1;
        if (item.empty())
            continue;
        std::size_t digits = 0;
        while (digits < item.size() && item[digits] >= '0' && item[digits] <= '9')
            ++digits;
        if (digits == 0)
            return "null";
        any = true;
        const int arch = std::stoi(std::string(item.substr(0, digits)));
        if (arch == cc && item.find("-virtual") == std::string_view::npos)
            found = true;
    }
    return any ? (found ? "true" : "false") : "null";
}
} // namespace

std::string fingerprint_json(int index, std::string_view cuda_architectures)
{
    int dev = 0;
    int runtime = 0;
    int driver = 0;
    check(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, dev), "cudaGetDeviceProperties");
    check(cudaRuntimeGetVersion(&runtime), "cudaRuntimeGetVersion");
    check(cudaDriverGetVersion(&driver), "cudaDriverGetVersion");
    char uuid[64];
    const auto* u = reinterpret_cast<const unsigned char*>(p.uuid.bytes);
    std::snprintf(uuid, sizeof uuid,
                  "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
                  "%02x%02x%02x%02x%02x%02x",
                  u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    char pci[32];
    std::snprintf(pci, sizeof pci, "%08x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID);
    std::ostringstream o;
    o << "{\"index\":" << index << ",\"name\":" << json_string(p.name) << ",\"uuid\":" << json_string(uuid)
      << ",\"pci_bus_id\":" << json_string(pci) << R"(,"cc":")" << p.major << "." << p.minor << R"(","sm_count":)"
      << p.multiProcessorCount << ",\"memory_bytes\":" << p.totalGlobalMem << ",\"cuda_runtime\":" << runtime
      << ",\"cuda_driver\":" << driver
      << ",\"sass_embedded\":" << sass_embedded(cuda_architectures, p.major * 10 + p.minor)
      << ",\"ecc\":" << (p.ECCEnabled ? "true" : "false") << "}";
    return o.str();
}

void synchronize() { check(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }
void profiler_start() { check(cudaProfilerStart(), "cudaProfilerStart"); }
void profiler_stop() { check(cudaProfilerStop(), "cudaProfilerStop"); }

std::optional<GpuReading> gpu_reading()
{
    // The NVML handle of the visible device, found once by its PCI address.
    static const std::optional<nvmlDevice_t> gpu = []() -> std::optional<nvmlDevice_t> {
        int dev = 0;
        char pci[32];
        nvmlDevice_t handle{};
        if (nvmlInit_v2() != NVML_SUCCESS || cudaGetDevice(&dev) != cudaSuccess ||
            cudaDeviceGetPCIBusId(pci, sizeof pci, dev) != cudaSuccess ||
            nvmlDeviceGetHandleByPciBusId_v2(pci, &handle) != NVML_SUCCESS)
            return std::nullopt;
        return handle;
    }();
    GpuReading r;
    if (!gpu || nvmlDeviceGetClockInfo(*gpu, NVML_CLOCK_SM, &r.sm_mhz) != NVML_SUCCESS ||
        nvmlDeviceGetCurrentClocksEventReasons(*gpu, &r.event_reasons) != NVML_SUCCESS)
        return std::nullopt;
    r.unix_s = std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    return r;
}

void range_push(const char* message) { nvtxRangePushA(message); }
void range_pop() { nvtxRangePop(); }
} // namespace atv_perf::device
