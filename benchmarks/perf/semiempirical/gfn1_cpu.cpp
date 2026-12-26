#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn1.h"
#include "gfn1_formamide.h"
namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn1.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN1 SCC and analytic forces on formamide clusters",
                  {"formamide"},
                  0.03,
                  1e-5}) {
    gfn1_formamide<ATV::cpu::Evaluate, ATV::cpu::semiempirical::GFN1>(s);
}
} // namespace
