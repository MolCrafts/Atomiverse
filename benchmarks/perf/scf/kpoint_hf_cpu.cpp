/// @file
/// @brief Fresh all-electron full-mesh HF and fixed-cell analytic forces.
#include "../core/perf.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/krhf.h"
#include "atomiverse/cpu/scf/kuhf.h"
#include <array>
#include <cmath>
#include <span>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

constexpr std::array<double, 3> positions[] = {{0.11, 0.23, 0.39}, {0.55, 0.31, 1.87}, {2.68, 2.03, 0.38},
                                               {3.03, 2.4, 2.31},  {3.91, 5.7, 4.8},   {4.01, 5.6, 6.31},
                                               {0.9, 2.8, 4.2},    {1.2, 3.13, 5.55}};
constexpr int atoms = std::size(positions);

// PySCF 2.15.1, H8/STO-3G FFTDF, 7 Bohr cube, shifted 2x1x1, 45^3,
// Ewald exchange. Point-charge limit of the local kernel, no projectors.
// atv_perf run --case scf.{krhf,kuhf}-cpu --threads 1, best of five
// alternating samples on AMD EPYC 9655, one thread each, load 138–256.
// H8 KRHF (8,8) 2.06956 s native, 2.03433 s Python, 28.0502 s PySCF 2.15.1.
// H8 KUHF (10,6) 2.76650 s native, 2.76072 s Python, 76.9700 s PySCF 2.15.1.
void measure(Session& s, int spin, double energy, std::span<const double, std::size_t{3} * atoms> forces)
{
    auto call = [&] {
        cpu::Frame frame(atoms);
        frame.box = cpu::Box::cubic(7 * units::kBohrInAngstrom);
        for (int i = 0; i < atoms; ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = positions[i][0] * units::kBohrInAngstrom;
            frame.span(kAtom_y)[i] = positions[i][1] * units::kBohrInAngstrom;
            frame.span(kAtom_z)[i] = positions[i][2] * units::kBohrInAngstrom;
        }
        auto solve = [&](auto&& method) {
            method.set_k_points({.mesh = {2, 1, 1}, .time_reversal = false});
            method.set_fft_mesh({45, 45, 45});
            return method.calc_forces(frame);
        };
        if (spin != 0)
            return solve(KUHF(BasisSet::STO3G, atoms + spin / 2, atoms - spin / 2, 0, 1e-11, 150));
        return solve(KRHF(BasisSet::STO3G, 0, 1e-11, 150));
    };
    s.warmup([&] { call(); });
    GradientResult result;
    s.measure(1, "call", [&] { result = call(); });
    double error = 0;
    for (size_t i = 0; i < forces.size(); ++i)
    {
        const double value =
            units::convert(result.forces.data()[i], units::Force::eVPerAngstrom, units::Force::HartreePerBohr);
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite periodic force");
        error = std::max(error, std::abs(value - forces[i]));
    }
    s.check_oracle("energy", result.energy / units::kHartreeInEv, energy, 1e-6, 0., "Ha", "PySCF 2.15.1 FFTDF");
    s.check_oracle("max_force_error", error, 0., 2e-6, 0., "Ha/Bohr", "PySCF 2.15.1 FFTDF");
}

ATV_PERF_CASE(s, {"scf.krhf-cpu", Backend::cpu, Scope::warm_e2e, "Periodic H8 KRHF plus analytic forces", {"h8"}})
{
    constexpr double forces[] = {
        0.005006082386187161,  -0.016241528168343747, 0.09499264341567093,   -0.054783659881653346,
        -0.027751121763738333, -0.09532377685231691,  0.09502118105099813,   0.03072841238663681,
        0.2044112902863271,    0.02318996932005582,   -0.03550079237670979,  -0.18936440657913298,
        0.01198687783468588,   -0.005741690843405804, 0.07654998694022341,   0.0012142943159961367,
        0.00630279740138287,   -0.0822086216659802,   -0.025456562970343405, 0.037413864731324915,
        0.08728917178828838,   -0.056178175931032776, 0.010790056015149346,  -0.09634627917685146};
    measure(s, 0, -4.292573271466367, forces);
}

ATV_PERF_CASE(s, {"scf.kuhf-cpu", Backend::cpu, Scope::warm_e2e, "Periodic H8 KUHF plus analytic forces", {"h8"}})
{
    constexpr double forces[] = {
        0.024313696196609613,  -0.003892954073324059, 0.09069320142950366,   -0.04213954690347129,
        -0.020238689626975587, -0.06950668485481681,  -0.021187419613374045, -0.008297853940177898,
        -0.1733564123892518,   0.017546922094235196,  0.023721959418383586,  0.16802009734295312,
        0.012473330972015167,  -0.00610899041392482,  0.05181312573797359,   -0.0016315165414184651,
        0.007007096546619823,  -0.06442899221399889,  0.016516366508096098,  0.02385434623862289,
        0.010041530565063406,  -0.005891828395452971, -0.016044918108382128, -0.01327585676824311};
    measure(s, 4, -4.105552594092976, forces);
}
} // namespace
