/// @file benchmarks/perf/semiempirical/dftb2_spin_fermi_cpu.cpp
/// @brief Neutral conjugated radical C(n)H(n+2), doublet, mio at 3000 K.
/// AMD EPYC 9754, one thread each, C281H283, SCC 1e-9 e. After one warm pair,
/// best of five alternating calls for forces and Mermin energy was 32.3971 s
/// for Python DFTB2.calc_forces and 52.6610 s for DFTB+ 26.1 (results.tag).
/// atv_perf run --case semiempirical.dftb2-spin-fermi-cpu --size 281 --threads 1
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/basis_data/dftb_spin_constants.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace
{
using namespace atv_perf;

ATV_PERF_CASE(s, {"semiempirical.dftb2-spin-fermi-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Thermal DFTB2 radical chain forces, --size is the odd carbon count",
                  {"evaluate"}})
{
    using namespace ATV;
    using namespace ATV::cpu::semiempirical;
    const int n = s.size(281);
    if (n < 3 || n % 2 == 0)
        throw std::invalid_argument("A doublet needs an odd chain of at least three carbons");
    cpu::Frame frame(2 * n + 2);
    frame.box = cpu::Box::cubic(4 * n + 34.);
    int atom = 0;
    const auto place = [&](int species, double x, double y) {
        frame.span(kAtom_atomic_number)[atom] = species;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_x)[atom] = x;
        frame.span(kAtom_y)[atom] = y;
        frame.span(kAtom_z)[atom] = 0;
        ++atom;
    };
    // Planar zigzag with C-C 1.40 Å, C-H 1.09 Å and 120 degree angles.
    for (int i = 0; i < n; ++i)
    {
        const double x = std::numbers::sqrt3 * .70 * i;
        const double sign = i % 2 == 0 ? 1. : -1.;
        place(6, x, .35 * sign);
        place(1, x, 1.44 * sign);
        if (i == 0 || i == n - 1)
            place(1, x + (i == 0 ? -1. : 1.) * std::numbers::sqrt3 * .545, -.195);
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster, 0, 2, 3000.};
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.set_convergence(1e-9);
    method.set_max_iter(300);
    auto call = [&] { method.calc_forces(frame); };
    s.warmup(call);
    s.measure(1, "call", call);
    s.metric("energy", method.last_energy(), "eV");
    s.metric("scc_iterations", method.last_scc_iterations(), "count");
    const auto occ = method.last_occupations();
    const int bands = 5 * n + 2;
    if (occ.size() != 2 * static_cast<std::size_t>(bands) || !(method.last_entropy() > 0))
        throw std::runtime_error("Expected two thermally occupied spectra");
    const double alpha = std::accumulate(occ.begin(), occ.begin() + bands, 0.);
    const double beta = std::accumulate(occ.begin() + bands, occ.end(), 0.);
    s.check_invariant("electron_count", alpha + beta - bands, 1e-9, "e", "Neutral valence population");
    s.check_invariant("spin", alpha - beta - 1., 1e-9, "e", "One unpaired electron");
}
} // namespace
