/// @file benchmarks/perf/scf/rpa_cuda.cu
/// @brief Full RHF and direct RPA on Cartesian STO-3G water chains.

#include "atomiverse/cuda/scf/rhf.cuh"
#include "atomiverse/cuda/scf/rpa.cuh"
#include "rpa_benchmark.h"

namespace {
using namespace atv_perf;
using namespace ATV::cuda::scf;

ATV_PERF_CASE(s, {"scf.rpa-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "RHF + direct RPA, STO-3G water chain",
                  {"warm", "response"},
                  0.03,
                  1e-4}) {
    RHF hf{ATV::cpu::scf::BasisSet::STO3G, 0,  1e-12,
           water_chain::kMaxIterations,    0., false};
    measure_rpa(s, hf, DirectRPA<RHF>{hf});
}
} // namespace
