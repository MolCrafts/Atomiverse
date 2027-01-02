/// @file benchmarks/perf/semiempirical/dftb2_potential_cpu.cpp
/// @brief Sample a Cartesian potential map of a water cluster at fixed SCC density.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/semiempirical/dftb2.h"

#include <array>
#include <cmath>
#include <iomanip>
#include <stdexcept>
#include <vector>

namespace
{
using namespace ATV;
using namespace ATV::cpu::semiempirical;
using namespace atv_perf;

// mio-1-1, 0 K, SCC to 1e-11 e. Only the potential query is timed.
// --size 80 --threads 1, 0.2 Å spacing, 512000 points. AMD EPYC 9965,
// best of five alternating calls after warm-up on one thread each.
// Atomiverse 0.133099 s, DFTB+ 26.1 dftbp_get_elstat_potential 0.134439 s.
// Maximum absolute difference over the grid was 9.42e-10 Hartree/e.
ATV_PERF_CASE(s, {"semiempirical.dftb2-electrostatic-potential-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "27 waters, --size n points per axis on a Cartesian grid",
                  {"potential"}})
{
    constexpr double water[][3] = {{0., 0., 0.}, {.757, 0., .586}, {-.742, .062, .612}};
    cpu::Frame frame(81);
    frame.box = cpu::Box::cubic(40.);
    for (int a = 0; a < frame.nlocal(); ++a)
    {
        const int m = a / 3;
        const int i = m / 9;
        const int j = m / 3 % 3;
        const int k = m % 3;
        frame.span(kAtom_tag)[a] = a + 1;
        frame.span(kAtom_atomic_number)[a] = a % 3 == 0 ? 8 : 1;
        frame.span(kAtom_x)[a] = 4. * i + water[a % 3][0];
        frame.span(kAtom_y)[a] = 4. * j + water[a % 3][1];
        frame.span(kAtom_z)[a] = 4. * k + water[a % 3][2];
    }
    DFTB2 method{DftbSkSet::MioSketch, DftbBoundary::cluster};
    method.set_convergence(1e-11);
    method.set_max_iter(300);
    method.calc_energy(frame);

    const int n = s.size(80);
    std::vector<std::array<double, 3>> points;
    points.reserve(static_cast<std::size_t>(n) * n * n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            for (int k = 0; k < n; ++k)
                points.push_back({.2 * i - 3.9, .2 * j - 3.9, .2 * k - 3.9});
        }
    }
    std::vector<double> values;
    auto query = [&] { values = method.electrostatic_potential(points); };
    s.warmup(query);
    s.measure(1, "call", query);
    if (values.size() != points.size() || !std::ranges::all_of(values, [](double v) { return std::isfinite(v); }))
        throw std::runtime_error("Expected one finite potential per grid point");
    const std::array reversed{points.back(), points.front()};
    const auto ends = method.electrostatic_potential(reversed);
    s.check_invariant("order", std::max(std::abs(ends[0] - values.back()), std::abs(ends[1] - values.front())), 1e-12,
                      "Hartree/e", "Changing the grid order preserves the potential at each point");
    s.artifact("potential.txt", [&](std::ostream& out) {
        out << std::setprecision(17);
        for (double value : values)
            out << value << '\n';
    });
}
} // namespace
