/// @file benchmarks/perf/semiempirical/dftb0_periodic_cpu.cpp
/// @brief Periodic water, mio-1-1, non-SCC, folded 3x1x1 mesh.
#include "atomiverse/cpu/semiempirical/dftb0.h"
#include "nddo_water.h"

#include <numeric>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::semiempirical;

ATV_PERF_CASE(s, {"semiempirical.dftb0-periodic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic DFTB0 forces on a folded 3x1x1 mesh, --size in waters",
                  {"forces"},
                  0.03,
                  1e-5})
{
    const int waters = s.size(128);
    auto frame = nddo_water::water_cluster(waters);
    const int layers = (waters + 15) / 16;
    frame.box = ATV::cpu::Box::orthorhombic(16., 16., 4. * layers);
    DFTB0 method(DftbBoundary::lattice);
    method.set_k_points({.mesh = {3, 1, 1}});
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    const auto q = frame.span(ATV::kAtom_charge);
    s.check_invariant("net_charge", std::accumulate(q.data(), q.data() + frame.nlocal(), 0.), 1e-7, "e",
                      "Neutral cell");
}
} // namespace
