#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/semiempirical/gfn0.h"
#include "gfn0_water.h"

namespace
{
using namespace ATV;
using namespace atv_perf;

// Additional element check for the same molecular GFN0 forces on one AMD EPYC 9965 thread.
// Translate regressions/systems.py silylborane on a 4 x 4 x 2 grid at 5.5 Å spacing
// (224 atoms, isolated neutral singlet, 0 K). Alternate two pairs, warming each
// calculator once before timing a call. Python GFN0.calc_forces took 0.10385 and
// 0.10311 s, xTB 6.8.0 singlepoint (accuracy 1) took 0.24957 and 0.25952 s.
ATV_PERF_CASE(s, {"semiempirical.gfn0-forces-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "GFN0 water clusters with a fresh or reused Evaluate driver",
                  {"fresh", "reuse"},
                  0.03,
                  1e-5})
{
    gfn0_water<ATV::cpu::Evaluate, ATV::cpu::semiempirical::GFN0>(s);
}
} // namespace
