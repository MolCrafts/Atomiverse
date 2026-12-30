/// @file benchmarks/perf/semiempirical/dftb2_cpu.cpp
/// @brief Fixed-charge Mermin energy of distorted AB graphite.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

// atv_perf run --case semiempirical.dftb2-fermi-periodic-cpu --size 6 --threads 1 --steps 1 --warmup 0 --repeats 1
// 288 C, 3000 K, folded 2x2x2, mio-1-1, SCC 1e-9 e, Ewald 1e-11, energy only.
// AMD EPYC 9655, one thread each, best of five alternating pairs after one warm pair.
// Atomiverse 38.0654 s, DFTB+ 26.1 with force printing off 55.3970 s.
ATV_PERF_CASE(s, {"semiempirical.dftb2-fermi-periodic-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Graphite at 3000 K, folded 2x2x2 mesh, --size n for n x n x 2 cells",
                  {"energy"}})
{
    const int n = s.size(5);
    constexpr double a = 2.46;
    constexpr double c = 6.70;
    const double height = a * std::numbers::sqrt3 / 2;
    cpu::Frame frame(8 * n * n);
    auto cell = Mat3::diagonal(n * a, n * height, 2 * c);
    cell(0, 1) = -n * a / 2;
    frame.box = cpu::Box(cell);
    constexpr double basis[][3] = {{0, 0, 0}, {1. / 3, 2. / 3, 0}, {1. / 3, 2. / 3, .5}, {2. / 3, 1. / 3, .5}};
    int atom = 0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < 2; ++k)
            {
                for (const auto& site : basis)
                {
                    const double t = atom + 1;
                    frame.span(kAtom_atomic_number)[atom] = 6;
                    frame.span(kAtom_tag)[atom] = atom + 1;
                    frame.span(kAtom_mass)[atom] = 12.011;
                    frame.span(kAtom_x)[atom] = a * (i + site[0] - (j + site[1]) / 2) + .011 * std::sin(t * 1.3);
                    frame.span(kAtom_y)[atom] = height * (j + site[1]) + .011 * std::sin(t * 2.1);
                    frame.span(kAtom_z)[atom] = c * (k + site[2]) + .011 * std::sin(t * 3.7);
                    ++atom;
                }
            }
        }
    }

    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 3000.);
    method.set_k_points({.mesh = {2, 2, 2}});
    method.set_convergence(1e-9);
    method.set_max_iter(300);
    method.set_ewald(12., 1e-11);
    auto call = [&] { method.calc_energy(frame); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            call();
    });
    if (!std::isfinite(method.last_energy()) || method.last_entropy() <= 0)
        throw std::runtime_error("Graphite requires finite free energy and positive electronic entropy");
    s.check_invariant("electron_count", method.last_electron_count() - 4. * atom, 1e-9, "e",
                      "Four valence electrons per carbon across the folded mesh");
}
} // namespace
