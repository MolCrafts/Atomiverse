#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "gfn0_water.h"

namespace {
using namespace ATV;
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.gfn0-forces.cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN0 water clusters with a fresh or reused Evaluate driver",
                  {"fresh", "reuse"},
                  0.03,
                  1e-5}) {
    gfn0_water<ATV::cpu::Evaluate, ATV::cpu::semiempirical::GFN0>(s);
}
} // namespace
