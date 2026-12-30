/// @file
/// @brief Fresh periodic HF solves with all six analytic stress components.
#include "../core/perf.h"
#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/krhf.h"
#include "atomiverse/cpu/scf/kuhf.h"
#include <array>
#include <cmath>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
using namespace atv_perf;

// PySCF 2.15.1 FFTDF kernel(), H8/STO-3G, 7 Bohr cube, shifted 2x1x1,
// 21³ grid, Ewald exchange, core guess, no DIIS, 1e-11 Ha and 1e-8
// orbital norm. Six symmetric central differences at strain 5e-4.
// atv_perf run --case 'scf.*hf-stress-cpu' --threads 1 --repeats 1
// Best of five alternating calls on AMD EPYC 9655, one active thread each.
// KRHF (spin 0) took 0.128722 s and PySCF took 28.5909 s.
// KUHF (spin 4) took 0.154588 s and PySCF took 79.8598 s.
void measure_stress(Session& s, bool unrestricted, const std::array<double, 6>& reference)
{
    static constexpr double xyz[][3] = {{.11, .23, .39},  {.55, .31, 1.87},  {2.68, 2.03, .38}, {3.03, 2.4, 2.31},
                                        {3.91, 5.7, 4.8}, {4.01, 5.6, 6.31}, {.9, 2.8, 4.2},    {1.2, 3.13, 5.55}};
    constexpr double bohr = units::kBohrInAngstrom;
    auto call = [&] {
        cpu::Frame frame(8);
        frame.box = cpu::Box::cubic(7 * bohr);
        for (size_t i = 0; i < std::size(xyz); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = 1;
            frame.span(kAtom_x)[i] = xyz[i][0] * bohr;
            frame.span(kAtom_y)[i] = xyz[i][1] * bohr;
            frame.span(kAtom_z)[i] = xyz[i][2] * bohr;
        }
        auto solve = [&](auto&& method) {
            method.set_k_points({.mesh = {2, 1, 1}, .time_reversal = false});
            method.set_fft_mesh({21, 21, 21});
            return method.calc_stress(frame);
        };
        if (unrestricted)
            return solve(KUHF(BasisSet::STO3G, 10, 6, 0, 1e-11, 200));
        return solve(KRHF(BasisSet::STO3G, 0, 1e-11, 200));
    };
    s.warmup([&] { call(); });
    std::array<double, 6> stress{};
    s.measure(1, "call", [&] { stress = call(); });
    constexpr const char* axes[] = {"xx", "yy", "zz", "xy", "xz", "yz"};
    for (size_t i = 0; i < stress.size(); ++i)
    {
        s.check_oracle(axes[i], stress[i] * bohr * bohr * bohr / units::kHartreeInEv, reference[i], 2e-6, 0.,
                       "Ha/Bohr³", "PySCF 2.15.1 FFTDF");
    }
}

ATV_PERF_CASE(s, {"scf.krhf-stress-cpu", Backend::cpu, Scope::warm_e2e, "Periodic restricted H8 stress", {"h8"}})
{
    measure_stress(s, false,
                   {0.0010114208451519578, 0.0008515281426348699, -0.001690060170484821, 8.601743189708237e-05,
                    -0.000359501876338013, -0.00024459437576862834});
}

ATV_PERF_CASE(s, {"scf.kuhf-stress-cpu", Backend::cpu, Scope::warm_e2e, "Periodic unrestricted H8 stress", {"h8"}})
{
    measure_stress(s, true,
                   {0.00026594236905817424, 0.0002886597654575782, 0.000790744475213849, 0.00020977650575097943,
                    -9.585190842791688e-05, 0.00010981822648656484});
}
} // namespace
