/// @file benchmarks/perf/core/device_hip.cu
/// @brief Device hooks of a HIP atv_perf: fingerprint of the visible device and
///        device synchronization between samples. There is no clock reading and
///        no capture window: --profile is an error.
#include <hip/hip_runtime.h>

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
void check(hipError_t e, const char* what)
{
    if (e != hipSuccess)
        throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}
} // namespace

std::string fingerprint_json(int index, std::string_view hip_architectures)
{
    int dev = 0;
    int runtime = 0;
    check(hipGetDevice(&dev), "hipGetDevice");
    hipDeviceProp_t p{};
    check(hipGetDeviceProperties(&p, dev), "hipGetDeviceProperties");
    check(hipRuntimeGetVersion(&runtime), "hipRuntimeGetVersion");
    char pci[32];
    std::snprintf(pci, sizeof pci, "%08x:%02x:%02x.0", p.pciDomainID, p.pciBusID, p.pciDeviceID);
    std::ostringstream o;
    o << "{\"index\":" << index << ",\"name\":" << json_string(p.name) << ",\"pci_bus_id\":" << json_string(pci)
      << ",\"cc\":" << json_string(p.gcnArchName) << ",\"compute_units\":" << p.multiProcessorCount
      << ",\"memory_bytes\":" << p.totalGlobalMem << ",\"hip_runtime\":" << runtime
      << ",\"hip_architectures\":" << json_string(hip_architectures) << ",\"ecc\":" << (p.ECCEnabled ? "true" : "false")
      << "}";
    return o.str();
}

void synchronize() { check(hipDeviceSynchronize(), "hipDeviceSynchronize"); }
void profiler_start()
{
    throw std::runtime_error("--profile opens a window for Nsight, which a HIP build does not have: "
                             "run atv_perf under rocprof without it");
}
void profiler_stop() {}
std::optional<GpuReading> gpu_reading() { return std::nullopt; }
void range_push(const char* /*unused*/) {}
void range_pop() {}
} // namespace atv_perf::device
