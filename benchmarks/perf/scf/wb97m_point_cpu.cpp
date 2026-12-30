/// @brief Semilocal ωB97M energy and seven partials on a resident collinear spin grid.
#include "../core/perf.h"
#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/xc/xc_functional.h"
#include "water_chain.h"
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <vector>

namespace
{
using namespace atv_perf;
using namespace ATV::electronic;
using namespace ATV::cpu::xc;

// atv_perf run --case scf.wb97m-point-cpu --size 4096 --threads 1
// 4096 waters (50,331,648 points), AMD EPYC 9655, best of five alternating calls:
// native 45.1876 s, PySCF 2.15.1 / LibXC 7.2.2 eval_xc(531, spin=1, deriv=1)
// with energy converted to Ha/Bohr³, 59.3824 s. Both use one thread.
ATV_PERF_CASE(
    s,
    {"scf.wb97m-point-cpu", Backend::cpu, Scope::kernel, "Semilocal WB97M on atom-centred water grids", {"polarized"}})
{
    // Independent monomers of water_chain, in local coordinates. Each atom
    // carries a normalized s Gaussian exp(-k r²), occupied once per spin
    // except for the beta O orbital on odd waters (occupation 0.65).
    const auto water = water_chain::make(1);
    constexpr std::size_t per_atom = std::size_t{16} * 16 * 16;
    const std::size_t n = static_cast<std::size_t>(s.size(128)) * (3 * per_atom);
    std::vector<double> input(7 * n);
    std::vector<double> output(8 * n);
    const auto in = [&](std::size_t i) { return std::span(input.data() + i * n, n); };
    const auto out = [&](std::size_t i) { return std::span(output.data() + i * n, n); };
    const auto y = water.span(ATV::kAtom_y);
    const auto z = water.span(ATV::kAtom_z);
    using ATV::units::kAngstromInBohr;
    for (std::size_t p = 0; p < n; ++p)
    {
        const auto atom = p / per_atom % 3;
        const auto offset = [](std::size_t index) { return 0.14 * (static_cast<double>(index % 16) - 7.5); };
        const double x = offset(p / 256);
        std::array<double, 2> gx{};
        std::array<double, 2> gy{};
        std::array<double, 2> gz{};
        for (int j = 0; j < 3; ++j)
        {
            const double dy = offset(p / 16) + (y[atom] - y[j]) * kAngstromInBohr;
            const double dz = offset(p) + (z[atom] - z[j]) * kAngstromInBohr;
            const double r2 = x * x + dy * dy + dz * dz;
            const double k = j == 0 ? 0.55 : 0.35;
            const double density = std::pow(2 * k / std::numbers::pi, 1.5) * std::exp(-2 * k * r2);
            for (int spin = 0; spin < 2; ++spin)
            {
                const double rho = spin == 1 && j == 0 && (p / (3 * per_atom)) % 2 ? 0.65 * density : density;
                in(spin)[p] += rho;
                gx[spin] -= 4 * k * x * rho;
                gy[spin] -= 4 * k * dy * rho;
                gz[spin] -= 4 * k * dz * rho;
                in(5 + spin)[p] += 2 * k * k * r2 * rho;
            }
        }
        const auto dot = [&](int a, int b) { return gx[a] * gx[b] + gy[a] * gy[b] + gz[a] * gz[b]; };
        in(2)[p] = dot(0, 0);
        in(3)[p] = dot(0, 1);
        in(4)[p] = dot(1, 1);
    }
    // First site is the polarized probe of python/tests/test_xc.py.
    constexpr std::array probe{0.375, 0.125, 0.08203125, -0.0234375, 0.03515625, 0.25, 0.09375};
    for (std::size_t i = 0; i < probe.size(); ++i)
        in(i)[0] = probe[i];
    const BuiltinXc xc(XCType::WB97M);
    const XcBatch batch{XcSpin::Collinear, in(0), in(1), in(2), in(3), in(4), in(5), in(6), {}, {}};
    XcOutput values{out(0), out(1), out(2), out(3), out(4), out(5), out(6), out(7), {}, {}};
    auto evaluate = [&] { xc.evaluate(batch, XcOrder::First, values); };
    s.warmup(evaluate);
    s.measure(static_cast<double>(n), "point", evaluate);
    constexpr std::array reference{
        -0.21702519242548646, -0.6284660181523158,   -0.5737244233366698,  -0.009896801812571712, 0.0,
        0.013848645590763323, -0.018030674467207818, 0.0068396063180904895};
    constexpr std::array names{"f", "vrho_a", "vrho_b", "vsigma_aa", "vsigma_ab", "vsigma_bb", "vtau_a", "vtau_b"};
    constexpr std::array units{"Ha/Bohr^3", "Ha",        "Ha",        "Ha Bohr^5",
                               "Ha Bohr^5", "Ha Bohr^5", "Ha Bohr^2", "Ha Bohr^2"};
    for (std::size_t i = 0; i < reference.size(); ++i)
    {
        s.check_oracle(names[i], out(i)[0], reference[i], 1e-12, 0, units[i],
                       "PySCF 2.15.1 / LibXC 7.2.2 eval_xc(531, spin=1, deriv=1)");
    }
}
} // namespace
