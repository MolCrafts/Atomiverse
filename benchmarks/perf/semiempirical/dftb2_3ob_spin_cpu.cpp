/// @file benchmarks/perf/semiempirical/dftb2_3ob_spin_cpu.cpp
/// @brief Neutral doublet [NH-CH2-CO]n-H, with a terminal nitrogen radical.
/// --size n sets the repeat count (7n+1 atoms, 19n+1 orbitals).
/// AMD EPYC 9754, --size 104 (729 atoms, 1977 orbitals), one active CPU thread each.
/// At 0 K, 3ob-3-1, explicit PBE shell matrices, SCC 1e-10 e, no restart. After one warm-up,
/// alternate fresh Python calc_forces and DFTB+ 26.1 (executable through results.tag).
/// Best of five pairs at one-minute load 23-82 was 65.151 s and 91.582 s respectively.
/// After separating the SCC stages, two more pairs at load 23-30 gave 79.770 s and 106.798 s.
/// Each pair checked energy, charges, atomic spins and every force component.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <cmath>
#include <numeric>

namespace
{
using namespace atv_perf;
ATV_PERF_CASE(s, {"semiempirical.dftb2-3ob-spin-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "3ob doublet amide chain with shell-resolved spin and analytic forces",
                  {"evaluate"},
                  0.03,
                  1e-5})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(104);
    cpu::Frame frame(7 * n + 1);
    int atom = 0;
    auto place = [&](int z, double x, double y, double height = 0.) {
        frame.span(kAtom_atomic_number)[atom] = z;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_x)[atom] = x;
        frame.span(kAtom_y)[atom] = y;
        frame.span(kAtom_z)[atom] = height;
        ++atom;
    };
    for (int i = 0; i < n; ++i)
    {
        const double x = 3.75 * i;
        const double y = .635 * (i % 2);
        const int sign = 1 - 2 * (i % 2);
        place(7, x, y);
        place(1, x, y - sign * 1.01);
        place(6, x + 1.26, y + sign * .73);
        place(1, x + 1.26, y + sign * 1.36, .89);
        place(1, x + 1.26, y + sign * 1.36, -.89);
        place(6, x + 2.59, y - sign * .035);
        place(8, x + 2.59, y - sign * 1.265);
        if (i + 1 == n)
            place(1, x + 3.54, y + sign * .515);
    }
    DFTB2 model{DftbSkSet::ThreeOb, DftbBoundary::cluster, 0, 2};
    model.set_spin(basis_data::kDftbSpinConstantsPbeHa, true);
    model.set_convergence(1e-10);
    model.set_max_iter(300);
    auto run = [&] { model.calc_forces(frame); };
    s.warmup(run);
    s.measure(1, "call", run);
    s.metric("energy", model.last_energy(), "eV");
    s.metric("scc_iterations", model.last_scc_iterations(), "count");
    const auto& spins = model.last_mulliken_spin();
    s.check_invariant("spin_error", std::abs(std::accumulate(spins.begin(), spins.end(), 0.) - 1.), 1e-8, "e",
                      "One unpaired electron");
    s.check_invariant("charge_residual", model.last_scc_residual(), model.tol(), "e", "Charge and spin residual");
}
} // namespace
