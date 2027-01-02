#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "gfn1_formamide.h"
#include "gfn1_halides.h"
#include "gfn1_wiberg.h"
namespace
{
using namespace ATV;
using namespace atv_perf;

// --variant formamide --size 88 --threads 1: 528 atoms, 1584 orbitals,
// 10000 K, maximum shell residual 1e-11 e, 500 iterations at most. Median
// of five calls after one warm-up: 2.130 s on one AMD EPYC 9655 thread and
// 1.652 s on a GeForce RTX 5090. Best single point and gradient at accuracy
// 5e-7, one thread: 7.292 s for the xtb 6.8.0 C API and 9.998 s for tblite
// 0.8.0 Calculator.singlepoint.
ATV_PERF_CASE(s, {"semiempirical.gfn1-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "GFN1 SCC and analytic forces on formamide or chlorofluoromethane clusters",
                  {"formamide", "halides"},
                  0.03,
                  1e-5})
{
    if (s.variant() == "halides")
    {
        gfn1_halides<ATV::cuda::semiempirical::GFN1>(s);
        return;
    }
    gfn1_formamide<ATV::cuda::Evaluate, ATV::cuda::semiempirical::GFN1, ATV::cuda::NeighborList>(s);
}

ATV_PERF_CASE(s, {"semiempirical.gfn1-wiberg-cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "GFN1 energy and Wiberg bond orders on an all-trans polyene, size in double bonds",
                  {"polyene"}})
{
    gfn1_wiberg<ATV::cuda::semiempirical::GFN1>(s);
}
} // namespace
