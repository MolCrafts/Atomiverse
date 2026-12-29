/// @file
/// @brief Fresh all-electron full-mesh HF and fixed-cell analytic forces.
#include "../core/perf.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/krhf.h"
#include "atomiverse/cpu/scf/kuhf.h"
#include <array>
#include <cmath>
#include <iterator>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

struct Site
{
    int number;
    double x, y, z; // Bohr
};

constexpr Site h8[] = {{1, 0.11, 0.23, 0.39}, {1, 0.55, 0.31, 1.87}, {1, 2.68, 2.03, 0.38}, {1, 3.03, 2.4, 2.31},
                       {1, 3.91, 5.7, 4.8},   {1, 4.01, 5.6, 6.31},  {1, 0.9, 2.8, 4.2},    {1, 1.2, 3.13, 5.55}};

// PySCF 2.15.1 FFTDF, STO-3G, shifted 2x1x1, Ewald exchange, 1e-11 Ha,
// orbital norm 1e-8. Point nuclei (zero local radius, no projectors).
// Compare the discrete derivative on the same grid. Tight oxygen cores
// give large grid forces here, so these are not continuum force estimates.
// atv_perf run --case scf.{krhf,kuhf}-cpu --threads 1 and Python
// calc_forces vs PySCF 2.15.1 kernel + gradient, core guess. Best of five
// alternating runs on AMD EPYC 9655 with one active thread each.
template <std::size_t N>
void measure(Session& s, const Site (&sites)[N], std::array<double, 3> box, std::array<int, 3> mesh, int spin,
             double energy, const double (&forces)[3 * N])
{
    auto call = [&] {
        cpu::Frame frame(N);
        constexpr double bohr = units::kBohrInAngstrom;
        frame.box = cpu::Box::orthorhombic(box[0] * bohr, box[1] * bohr, box[2] * bohr);
        int electrons = 0;
        for (std::size_t i = 0; i < N; ++i)
        {
            const auto& site = sites[i];
            electrons += site.number;
            frame.span(kAtom_atomic_number)[i] = site.number;
            frame.span(kAtom_x)[i] = site.x * bohr;
            frame.span(kAtom_y)[i] = site.y * bohr;
            frame.span(kAtom_z)[i] = site.z * bohr;
        }
        auto solve = [&](auto&& method) {
            method.set_k_points({.mesh = {2, 1, 1}, .time_reversal = false});
            method.set_fft_mesh(mesh);
            return method.calc_forces(frame);
        };
        if (spin != 0)
            return solve(KUHF(BasisSet::STO3G, electrons + spin / 2, electrons - spin / 2, 0, 1e-11, 150));
        return solve(KRHF(BasisSet::STO3G, 0, 1e-11, 150));
    };
    s.warmup([&] { call(); });
    GradientResult result;
    s.measure(1, "call", [&] { result = call(); });
    double error = 0;
    for (size_t i = 0; i < std::size(forces); ++i)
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

// Two distorted waters (6 atoms), load 115–167. Native 7.00904 s,
// Python 7.38832 s, PySCF 2.15.1 63.9073 s.
ATV_PERF_CASE(s, {"scf.krhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic distorted water KRHF plus analytic forces",
                  {"water", "h8"}})
{
    if (s.variant() == "h8")
    {
        constexpr double forces[] = {
            0.005006082386187161,  -0.016241528168343747, 0.09499264341567093,   -0.054783659881653346,
            -0.027751121763738333, -0.09532377685231691,  0.09502118105099813,   0.03072841238663681,
            0.2044112902863271,    0.02318996932005582,   -0.03550079237670979,  -0.18936440657913298,
            0.01198687783468588,   -0.005741690843405804, 0.07654998694022341,   0.0012142943159961367,
            0.00630279740138287,   -0.0822086216659802,   -0.025456562970343405, 0.037413864731324915,
            0.08728917178828838,   -0.056178175931032776, 0.010790056015149346,  -0.09634627917685146};
        measure(s, h8, {7, 7, 7}, {45, 45, 45}, 0, -4.292573271466367, forces);
        return;
    }
    constexpr Site sites[] = {{8, 2.70, 2.80, 2.34}, {1, 4.21, 2.78, 3.35}, {1, 1.25, 2.95, 3.44},
                              {8, 2.77, 2.69, 7.84}, {1, 4.28, 2.67, 8.85}, {1, 1.32, 2.84, 8.94}};
    constexpr double forces[] = {
        -430.0707467984509,  430.40810551376455,    100.46178182442091,   0.014848030432478065,  0.004766885299354581,
        0.08595607096733282, -0.007240410225183069, 0.011030796653872688, 0.055896983244213994,  200.54003942666182,
        -127.78146302025586, -65.97728310472495,    -0.03999805921057065, -0.010330644473519713, -0.09829341122734037,
        0.04334751750484056, -0.01143086989202588,  -0.09830769628519787};
    measure(s, sites, {5.5, 5.5, 11}, {35, 35, 75}, 0, -143.2052045079076, forces);
}

// Two OH radicals (4 atoms, 20 alpha and 16 beta), load 126–172.
// Native 5.47584 s, Python 5.53431 s, PySCF 2.15.1 58.8253 s.
ATV_PERF_CASE(s, {"scf.kuhf-cpu",
                  Backend::cpu,
                  Scope::warm_e2e,
                  "Periodic hydroxyl radicals KUHF plus analytic forces",
                  {"oh", "h8"}})
{
    if (s.variant() == "h8")
    {
        constexpr double forces[] = {
            0.024313696196609613,  -0.003892954073324059, 0.09069320142950366,   -0.04213954690347129,
            -0.020238689626975587, -0.06950668485481681,  -0.021187419613374045, -0.008297853940177898,
            -0.1733564123892518,   0.017546922094235196,  0.023721959418383586,  0.16802009734295312,
            0.012473330972015167,  -0.00610899041392482,  0.05181312573797359,   -0.0016315165414184651,
            0.007007096546619823,  -0.06442899221399889,  0.016516366508096098,  0.02385434623862289,
            0.010041530565063406,  -0.005891828395452971, -0.016044918108382128, -0.01327585676824311};
        measure(s, h8, {7, 7, 7}, {45, 45, 45}, 4, -4.105552594092976, forces);
        return;
    }
    constexpr Site sites[] = {{8, 0., 0., 2.34}, {1, 0., 0., 4.15}, {8, 0., 0., 7.84}, {1, 0., 0., 9.68}};
    constexpr double forces[] = {1.0062531063777887e-14,  4.48066627635555e-14,    141.36442001264223,
                                 1.2737501118054159e-15,  2.116024722998942e-16,   1.0260807509202947,
                                 -2.5056330783591257e-13, -1.2809996493352485e-13, -136.52781745129823,
                                 7.930762286644428e-16,   -1.4916098230281563e-16, 0.7628200938229255};
    measure(s, sites, {5.5, 5.5, 11}, {35, 35, 75}, 4, -171.705489321195, forces);
}

} // namespace
