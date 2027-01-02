#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/gfn0.cuh"
#include "gfn0_water.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn0-forces-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "GFN0 water clusters with a fresh or reused Evaluate driver",
                  {"fresh", "reuse"},
                  0.03,
                  1e-5})
{
    gfn0_water<ATV::cuda::Evaluate, ATV::cuda::semiempirical::GFN0, ATV::cuda::NeighborList>(s);
}
} // namespace
