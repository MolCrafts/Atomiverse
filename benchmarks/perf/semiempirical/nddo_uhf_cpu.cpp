#include "atomiverse/cpu/semiempirical/am1_solver.h"
#include "nddo_uhf.h"

namespace {
using namespace atv_perf;
ATV_PERF_CASE(
    s,
    {"semiempirical.nddo-uhf.cpu",
     Backend::cpu,
     Scope::warm_e2e,
     "Standalone AM1 doublet forces on aminoalkoxy, size in methylene groups",
     {"cold", "warm"},
     0.03,
     1e-5}) {
    nddo_uhf::measure<ATV::cpu::semiempirical::AM1>(s);
}
} // namespace
