/// @file benchmarks/perf/semiempirical/dftb2_3ob_charge_cpu.cpp
/// @brief Hydrated ammonium, isolated 3ob. --size n sets the number of water molecules.
/// AMD EPYC 9655, 1385 atoms, 0 K, SCC 1e-11 e, one thread, best of five alternating fresh solves.
/// Energy, charges and forces took 43.3174 s native, 44.9489 s via Python calc_forces and 55.7120 s
/// via the DFTB+ 26.1 library (set_geometry, get_gradients, get_energy and get_gross_charges).
/// atv_perf run --case semiempirical.dftb2-3ob-charge-cpu --size 460 --threads 1 --warmup 0 --repeats 1
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <vector>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-3ob-charge-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "DFTB2 3ob hydrated ammonium, energy, charges and forces",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(460);
    cpu::Frame frame(5 + 3 * n);
    auto place = [&](int a, int species, double x, double y, double z) {
        frame.span(kAtom_atomic_number)[a] = species;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_x)[a] = x;
        frame.span(kAtom_y)[a] = y;
        frame.span(kAtom_z)[a] = z;
    };
    place(0, 7, 0, 0, 0);
    place(1, 1, .62, .59, .58);
    place(2, 1, .58, -.64, -.57);
    place(3, 1, -.56, .62, -.63);
    place(4, 1, -.61, -.58, .59);

    // Fill successive shells at 30.37 Å³ per water. Reverse alternate layers
    // to limit the net dipole and perturb the sites to break cubic symmetry.
    std::vector<std::array<int, 4>> sites;
    const int r = static_cast<int>(std::ceil(std::cbrt(n)));
    for (int i = -r; i <= r; ++i)
    {
        for (int j = -r; j <= r; ++j)
        {
            for (int k = -r; k <= r; ++k)
                sites.push_back({i * i + j * j + k * k, i, j, k});
        }
    }
    std::ranges::sort(sites);
    for (int w = 0; w < n; ++w)
    {
        const auto& site = sites[w + 1];
        const double x = 3.12 * site[1] + .04 * std::sin(w);
        const double y = 3.12 * site[2] + .03 * std::cos(2 * w);
        const double z = 3.12 * site[3] + .04 * std::sin(3 * w);
        const double sign = site[3] % 2 == 0 ? 1. : -1.;
        place(5 + 3 * w, 8, x, y, z);
        place(6 + 3 * w, 1, x + sign * .96, y, z);
        place(7 + 3 * w, 1, x - sign * .24, y + sign * .93, z + .1);
    }
    DFTB2 model{DftbSkSet::ThreeOb, DftbBoundary::cluster, 1};
    model.set_convergence(1e-11);
    model.set_max_iter(300);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    const auto& q = model.last_charges();
    s.check_invariant("charge_error", std::abs(std::accumulate(q.begin(), q.end(), 0.) - 1.), 1e-8, "e",
                      "Total ammonium charge");
    s.check_invariant("charge_residual", model.last_scc_residual(), model.tol(), "e", "Maximum SCC residual");
}
} // namespace
