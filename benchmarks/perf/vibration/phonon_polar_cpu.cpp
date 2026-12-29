// Alternating Na/Cl ring, 16 sites, k = 2 eV/Å² in a 10 Å cube. Gonze & Lee (1997) trace.
// atv_perf run --case vibration.phonon-polar-cpu --threads 1 --warmup 1 --repeats 5 --json -
// AMD EPYC 9655, one thread, load 138–143. Best of five samples of 48 calls, per 101 directions:
// 4.595 ms native and 4.818 ms via PhononDispersion.gamma_frequencies_cm. Closed form has no runtime.
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::vib;

ATV_PERF_CASE(s, {"vibration.phonon-polar-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Directional polar Gamma spectra of an alternating spring ring",
                  {"ring"}})
{
    constexpr int sites = 16;
    constexpr int count = 101;
    constexpr int batches = 48;
    using Tensor = std::array<std::array<double, 3>, 3>;
    const Tensor dielectric{{{4, 1, 0}, {1, 5, 0}, {0, 0, 6}}};
    std::vector<Tensor> born(sites);
    ATV::cpu::Frame unit(sites);
    unit.box = ATV::cpu::Box::cubic(10);
    xt::xtensor<double, 2> h = xt::zeros<double>({3 * sites, 3 * sites});
    for (int i = 0; i < sites; ++i)
    {
        unit.span(ATV::kAtom_atomic_number)[i] = i % 2 == 0 ? 11 : 17;
        const double sign = i % 2 == 0 ? 1.0 : -1.0;
        born[i] = {{{2 * sign, sign, 0}, {0, 3 * sign, 0}, {0, 0, sign}}};
        for (int a = 0; a < 3; ++a)
        {
            const int j = 3 * i + a;
            const int k = (j + 3) % (3 * sites);
            h(j, j) = 4;
            h(j, k) = h(k, j) = -2;
        }
    }
    std::vector<std::array<double, 3>> directions;
    for (int j = 0; j < count; ++j)
    {
        const double angle = 2 * nist::PI * j / count;
        directions.push_back({std::cos(angle), std::sin(angle), 1});
    }
    PhononDispersion path;
    std::vector<std::vector<double>> rows;
    auto compute = [&] {
        for (int i = 0; i < batches; ++i)
            rows = path.gamma_frequencies_cm(h, unit, 1, 1, 1, directions, born, dielectric);
    };
    s.warmup(compute);
    s.measure(batches * count, "direction", compute);

    const double mass_sum = (sites / 2.0) * (1 / 22.98976928 + 1 / 35.45);
    const double base = 12 * nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2 * mass_sum;
    const double prefactor = 4 * nist::PI * mass_sum * std::pow(nist::BOHR / 10, 3);
    double translation = 0;
    double trace_error = 0;
    for (int j = 0; j < count; ++j)
    {
        const auto [x, y, z] = directions[j];
        const double norm2 = 4 * x * x + (x + 3 * y) * (x + 3 * y) + z * z;
        const double screening = 4 * x * x + 2 * x * y + 5 * y * y + 6 * z * z;
        double trace = 0;
        for (int i = 0; i < 3 * sites; ++i)
        {
            const double w = rows.at(j).at(i) / nist::au2wavenumber();
            if (!std::isfinite(w))
                throw std::runtime_error("Nonfinite directional frequency");
            trace += w * std::abs(w);
            if (i < 3)
                translation = std::max(translation, w * w);
        }
        trace_error = std::max(trace_error, std::abs(trace - base - prefactor * norm2 / screening));
    }
    s.check_invariant("translation", translation, 1e-12, "Ha/bohr^2/amu", "Three free translations");
    s.check_invariant("trace", trace_error, 1e-12, "Ha/bohr^2/amu", "Rank-one increase of the trace");
}
} // namespace
