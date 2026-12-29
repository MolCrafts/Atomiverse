// 512 Si sites (8³), k=2 and delta=0.5 eV/Å². Closed-form spring spectrum.
// atv_perf run --case 'vibration.phonon-*-cpu' --threads 1 --warmup 1 --repeats 5 --json -
#include "../core/perf.h"
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/vibration/internal/acoustic_sum_rule.h"
#include "atomiverse/cpu/vibration/nist_constants.h"
#include "atomiverse/cpu/vibration/phonon_dispersion.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>
#include <vector>

namespace
{
using namespace atv_perf;
using namespace ATV::cpu::vib;
using internal::AcousticSumRule;

constexpr int side = 8;
constexpr int sites = side * side * side;
constexpr int dim = 3 * sites;
constexpr double spring = 2;
constexpr double delta = 0.5;

// Periodic simple cubic lattice with isotropic springs on each axial link.
xt::xtensor<double, 2> spring_lattice()
{
    xt::xtensor<double, 2> h = xt::zeros<double>({dim, dim});
    for (int i = 0; i < sites; ++i)
    {
        for (int a = 0; a < 3; ++a)
        {
            const int row = 3 * i + a;
            h(row, row) = 6 * spring + delta;
            for (int stride : {1, side, side * side})
            {
                const int j = i + stride - ((i / stride) % side == side - 1 ? side * stride : 0);
                h(row, 3 * j + a) = h(3 * j + a, row) = -spring;
            }
        }
    }
    return h;
}

ATV_PERF_CASE(s, {"vibration.phonon-asr-cpu",
                  Backend::cpu,
                  Scope::kernel,
                  "Translational projection of supercell force constants",
                  {"cubic"}})
{
    const auto raw = spring_lattice();
    auto h = raw;
    std::array<double, std::size_t{9} * sites> scratch{};
    auto project = [&] { AcousticSumRule::project(h, scratch.data()); };
    auto reset = [&] { std::ranges::copy(raw, h.begin()); };
    s.warmup([&] {
        reset();
        project();
    });
    s.measure({.units = sites, .unit = "atom", .run = project, .reset = reset, .subtract = {}, .recorded = {}});
    double residual = 0;
    for (int i = 0; i < dim; ++i)
    {
        for (int b = 0; b < 3; ++b)
        {
            double sum = 0;
            for (int j = b; j < dim; j += 3)
            {
                sum += h(i, j);
            }
            residual = std::max(residual, std::abs(sum));
        }
    }
    s.check_invariant("translation", residual, 1e-12 * (6 * spring + delta), "eV/A^2", "Cartesian row sums");
}

ATV_PERF_CASE(s, {"vibration.phonon-dispersion-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Interpolate corrected cubic spring force constants from Gamma to X",
                  {"cubic"}})
{
    auto h = spring_lattice();
    std::array<double, std::size_t{9} * sites> scratch{};
    AcousticSumRule::project(h, scratch.data());
    ATV::cpu::Frame unit(1);
    unit.box = ATV::cpu::Box::cubic(4.0);
    unit.span(ATV::kAtom_atomic_number)[0] = 14;
    PhononDispersion path;
    std::vector<std::array<double, 3>> points;
    for (int i = 0; i <= 100; ++i)
    {
        points.push_back({i / 200., 0., 0.});
    }
    path.set_qfrac(std::move(points));
    PhononDispersionResult bands;
    auto compute = [&] { bands = path.compute(h, unit, side, side, side, /*average_origins=*/true); };
    s.warmup(compute);
    s.measure(101, "q", compute);
    const double factor = nist::au2wavenumber() * std::sqrt(nist::EV_PER_ANG2_TO_HARTREE_PER_BOHR2);
    const double expected = (4 * spring + delta) / 28.085;
    for (const auto index : {0, 100})
    {
        double error = 0;
        for (const double w : bands.frequencies_cm.at(index))
        {
            error = std::max(error, std::abs(w * std::abs(w) / (factor * factor) - (index == 0 ? 0 : expected)));
        }
        s.check_invariant(index == 0 ? "gamma" : "x", error, 1e-12 * (6 * spring + delta) / 28.085, "eV/A^2/amu",
                          "Squared endpoint frequencies");
    }
}
} // namespace
