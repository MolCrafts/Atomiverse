/// @file benchmarks/perf/semiempirical/dftb2_bands_cpu.cpp
/// @brief Graphene bands on a Gamma-M-K-Gamma path at fixed SCC density.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

// atv_perf run --case semiempirical.dftb2-bands-cpu --size 11 --threads 1 --steps 1
// mio-1-1, 300 K, Gamma SCC to 1e-10 e, Ewald 1e-11. Time the path after SCC.
// AMD EPYC 9754, 242 carbon atoms, 968 bands at 40 points. One active thread
// per program, best of five alternating pairs after a warm-up pair. Python
// bands(path) took 18.13957 s (99.99% CPU). DFTB+ 26.1 Klines with
// ReadInitialCharges and one diagonalization per point took 47.51457 s
// (99.67% CPU). Including the initial SCC, 18.49637 s and 48.33383 s.
// Maximum error over all results.tag eigenvalues was 2.1e-12 eV or less.
// The next size (288 atoms) exceeded the 120 s limit in the reference warm-up.
ATV_PERF_CASE(s, {"semiempirical.dftb2-bands-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Graphene, 40 points at fixed density, --size n for n x n cells",
                  {"bands"}})
{
    const int n = s.size(11);
    constexpr double a = 2.46;
    constexpr double height = a * std::numbers::sqrt3 / 2;
    auto cell = Mat3::diagonal(n * a, n * height, 14.);
    cell(0, 1) = -n * a / 2;
    cpu::Frame frame(2 * n * n);
    frame.box = cpu::Box(cell);
    for (int atom = 0; atom < frame.nlocal(); ++atom)
    {
        const int i = atom / (2 * n);
        const int j = atom / 2 % n;
        const double x = i + (atom % 2) / 3.;
        const double y = j + 2. * (atom % 2) / 3.;
        frame.span(kAtom_atomic_number)[atom] = 6;
        frame.span(kAtom_tag)[atom] = atom + 1;
        frame.span(kAtom_x)[atom] = a * (x - y / 2);
        frame.span(kAtom_y)[atom] = height * y;
        frame.span(kAtom_z)[atom] = 7.;
    }
    DFTB2 method(DftbSkSet::MioSketch, DftbBoundary::lattice, 0, 1, 300.);
    method.set_ewald(12., 1e-11);
    method.set_convergence(1e-10);
    method.set_max_iter(300);
    method.calc_energy(frame);

    constexpr double corners[][2] = {{0., 0.}, {.5, 0.}, {1. / 3, 1. / 3}, {0., 0.}};
    std::array<std::array<double, 3>, 40> path{};
    for (int i = 0; i < 39; ++i)
    {
        const int edge = i / 13;
        for (int j = 0; j < 2; ++j)
            path[i][j] = std::lerp(corners[edge][j], corners[edge + 1][j], (i % 13) / 13.);
    }
    std::vector<double> levels;
    auto call = [&] { levels = method.bands(path); };
    s.warmup(call);
    const auto calls = s.steps(1);
    s.measure(calls, "call", [&] {
        for (BigInt i = 0; i < calls; ++i)
            call();
    });
    const int bands = 4 * frame.nlocal();
    if (levels.size() != path.size() * bands || !std::ranges::all_of(levels, [](double e) { return std::isfinite(e); }))
        throw std::runtime_error("Expected all graphene bands along the path");
    double error = 0.;
    for (int i = 0; i < bands; ++i)
        error = std::max(error, std::abs(levels[i] - levels[levels.size() - bands + i]));
    s.check_invariant("gamma", error, 1e-10, "eV", "The path starts and ends at the same point");
}
} // namespace
