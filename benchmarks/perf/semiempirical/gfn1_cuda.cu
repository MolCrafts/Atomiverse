#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "gfn1_formamide.h"
namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn1.cuda",
                  Backend::cuda,
                  Scope::warm_e2e,
                  "GFN1 SCC and analytic forces on formamide clusters",
                  {"formamide"},
                  0.03,
                  1e-5}) {
    gfn1_formamide<ATV::cuda::Evaluate, ATV::cuda::semiempirical::GFN1>(s);
}
} // namespace
