/// @file benchmarks/perf/semiempirical/dftb0.cu
/// @brief Non-SCC mio water clusters and all-trans polyenes.
#include "atomiverse/cuda/semiempirical/dftb0.cuh"
#include "dftb0_water.h"

namespace
{
using namespace atv_perf;
using ATV::cuda::semiempirical::DFTB0;

ATV_PERF_CASE(s, {"semiempirical.dftb0-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "DFTB0 water clusters or polyene, --size in molecules or double bonds",
                  {"energy-cold", "energy-warm", "forces-cold", "forces-warm", "polyene"},
                  0.03,
                  1e-5})
{
    dftb0_water<DFTB0>(s);
}
} // namespace
