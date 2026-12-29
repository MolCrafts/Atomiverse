#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"
#include "atomiverse/cpu/vibration/supercell.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace
{
using namespace ATV;
using namespace atv_perf;

// atv_perf run --case vibration.phonon-supplied-cpu --threads 1 --repeats 5
// AMD EPYC 9655, one thread, best of five after one warm-up, 512 sites and 201 points.
// Native 33.55 ms. Python path.compute_from_cartesian(unit, supercell, h, 4, 4, 4,
// hessian_units="eV/Angstrom^2") 35.45 ms including validation and copying.
// Both reuse the inputs below. The reference is the closed-form cubic spectrum (CODATA 2014).
ATV_PERF_CASE(s, {"vibration.phonon-supplied-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Interpolate 512-site Cartesian force constants at 201 q points",
                  {"c512"}})
{
    cpu::Frame unit(8);
    unit.box = cpu::Box::cubic(2);
    for (int i = 0; i < 8; ++i)
    {
        unit.span(kAtom_atomic_number)[i] = 6;
        unit.span(kAtom_x)[i] = (i >> 2) & 1;
        unit.span(kAtom_y)[i] = i / 2 % 2;
        unit.span(kAtom_z)[i] = i % 2;
    }
    const auto supercell = cpu::vib::expand_supercell(unit, 4, 4, 4);
    xt::xtensor<double, 2> h = xt::zeros<double>({1536, 1536});
    // Simple cubic, k = 1 eV/Å² per Cartesian component. Each site has
    // three forward bonds, enumerated once in image then basis order.
    const auto site = [](int x, int y, int z) {
        const int cell = (x / 2 * 4 + y / 2) * 4 + z / 2;
        return 8 * cell + 4 * (x % 2) + 2 * (y % 2) + z % 2;
    };
    for (int i = 0; i < 512; ++i)
    {
        const int x = static_cast<int>(supercell.span(kAtom_x)[i]);
        const int y = static_cast<int>(supercell.span(kAtom_y)[i]);
        const int z = static_cast<int>(supercell.span(kAtom_z)[i]);
        for (int j : {site((x + 1) % 8, y, z), site(x, (y + 1) % 8, z), site(x, y, (z + 1) % 8)})
        {
            for (int d = 0; d < 3; ++d)
            {
                const int a = 3 * i + d;
                const int b = 3 * j + d;
                h(a, a) += 1;
                h(b, b) += 1;
                h(a, b) -= 1;
                h(b, a) -= 1;
            }
        }
    }
    cpu::vib::PhononDispersion path;
    std::vector<std::array<double, 3>> points;
    for (int j = 0; j <= 200; ++j)
        points.push_back({j / 400., j / 600., j / 800.});
    path.set_qfrac(std::move(points));
    cpu::vib::PhononDispersionResult bands;
    auto compute = [&] { bands = path.compute_from_cartesian(unit, supercell, h, 4, 4, 4); };
    s.warmup(compute);
    s.measure(1, "path", compute);
    s.metric("atoms", 512, "count");

    // Fold the scalar Bloch eigenvalue into the eight-site basis.
    constexpr double factor = 521.4709003339824; // CODATA 2014, cm^-1 per sqrt(eV/Å²/amu)
    double relative = 0;
    double zero = 0;
    for (std::size_t j = 0; j < path.qfrac().size(); ++j)
    {
        std::array<double, 8> roots{};
        for (int g = 0; g < 8; ++g)
        {
            for (int d = 0; d < 3; ++d)
            {
                const double sine = std::sin(std::numbers::pi * (path.qfrac()[j][d] + ((g >> d) & 1)) / 2);
                roots[g] += 4 * sine * sine / 12.011;
            }
        }
        std::ranges::sort(roots);
        for (int k = 0; k < 24; ++k)
        {
            const double value = bands.frequencies_cm.at(j).at(k) / factor;
            if (!std::isfinite(value))
                throw std::runtime_error("Nonfinite phonon frequency");
            if (roots[k / 3] == 0)
            {
                zero = std::max(zero, value * value);
            }
            else
            {
                relative = std::max(relative, std::abs(value / std::sqrt(roots[k / 3]) - 1));
            }
        }
    }
    s.check_oracle("frequency_error", relative, 0, 1e-8, 0, "relative", "Simple cubic Bloch roots folded at (q+g)/2");
    s.check_invariant("translation", zero, 1e-12, "eV/Angstrom^2/amu", "Three zero modes at Gamma");
}
} // namespace
