/// @file benchmarks/perf/semiempirical/dftb2_point_charges_cpu.cpp
/// @brief A quantum water layer surrounded by fixed three-site waters.
#include "../core/perf.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"
#include "nddo_water.h"

#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace
{
using namespace atv_perf;

// AMD EPYC 9965, one thread, mio-1-1, 0 K, SCC 1e-10 e from neutral
// atoms. Scale --size through 16, 24, 32 and 40. At 40 the solvent has
// 187200 sites. Best warm call in five alternating pairs on the same input:
// Python calc_forces 0.148287 s, DFTB+ 26.1 library get_gradients,
// get_energy and get_gross_charges 0.307649 s. Both exclude input setup.
// Compare the site forces to forces_ext_charges in results.tag from
// the same DirectRead input, outside the timed calls.
ATV_PERF_CASE(s, {"semiempirical.dftb2-point-charges-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Molecular mio SCC forces on 16 waters and a cube of external water sites",
                  {"evaluate"}})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    auto frame = nddo_water::water_cluster(16);
    const int n = s.size(40);
    std::vector<std::array<StorageReal, 3>> sites;
    std::vector<StorageReal> charges;
    // Leave the central plane for the quantum waters. Reverse alternate
    // layers to limit the macroscopic dipole of the solvent.
    for (int k = -n / 2; k < n - n / 2; ++k)
    {
        if (k == 0)
            continue;
        const double sign = k % 2 == 0 ? 1. : -1.;
        for (int j = 0; j < n; ++j)
        {
            for (int i = 0; i < n; ++i)
            {
                const double x = 6. + 3.2 * (i - .5 * (n - 1));
                const double y = 6. + 3.2 * (j - .5 * (n - 1));
                const double z = 3.2 * k;
                sites.push_back({x, y, z});
                sites.push_back({x + sign * .96, y, z});
                sites.push_back({x - sign * .24, y + sign * .93, z + .1});
                charges.insert(charges.end(), {-.834, .417, .417});
            }
        }
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    method.set_point_charges(std::move(sites), std::move(charges));
    auto run = [&] { method.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    std::array<double, 3> net{};
    const std::array forces{frame.span(kAtom_fx), frame.span(kAtom_fy), frame.span(kAtom_fz)};
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        for (int k = 0; k < 3; ++k)
            net[k] += forces[k][a];
    }
    for (const auto& row : method.last_point_charge_forces())
    {
        for (int k = 0; k < 3; ++k)
            net[k] += row[k];
    }
    s.check_invariant("net_force", std::hypot(net[0], net[1], net[2]), 1e-8, "eV/Å",
                      "The molecule and point charges exchange equal and opposite forces");
}
} // namespace
