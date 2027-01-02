#include "atomiverse/cuda/semiempirical/ipea.cuh"
#include "ipea_forces.h"

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.ipea-forces-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "IPEA energy and analytic forces on water or formamide clusters",
                  {"fresh", "formamide"},
                  0.03,
                  1e-5})
{
    ipea_forces<ATV::cuda::semiempirical::IPEA>(s);
}
} // namespace
