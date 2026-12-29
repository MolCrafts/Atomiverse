/// @file tests/cpu/potentials/test_pair_yukawa.cpp
/// @brief Unit tests of `cpu::PairYukawa` (cpu/potentials/pair_yukawa.h):
///        analytic shifted energy and force, the virial
///        (`pair_virial_helpers.h`) and the force/stress requests.
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_yukawa.h"

#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

namespace
{

cpu::Frame dimer(double r)
{
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = r;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(50.0);
    return f;
}

} // namespace

TEST(PairYukawa, LaunchMatchesAnalyticShiftedEnergyAndForce)
{
    const double A = 2.0;
    const double kappa = 0.5;
    const double rc = 10.0;
    const double r = 3.0;
    const double U_un = A * std::exp(-kappa * r) / r;
    const double U_rc = A * std::exp(-kappa * rc) / rc;
    const double U = U_un - U_rc;
    const double dUdr = -A * std::exp(-kappa * r) * (kappa / r + 1.0 / (r * r));
    // Force on atom 0 along +x toward 1 when A>0 is repulsive → F0x < 0
    const double F0x = -(-dUdr); // magnitude dU/dr < 0 so -dUdr > 0 ...
    // U decreases with r for A>0? dUdr = -A e (...)<0 so U decreases → attractive?
    // Wait: A>0 Yukawa is typically repulsive: U = +A e/r > 0, dU/dr < 0 means
    // energy decreases as r increases → repulsive force pushing particles apart.
    // F on particle 0: points away from 1 → −x → F0x < 0.
    // F = −∇U; ∇_0 U = dU/dr * ∂r/∂x0; r = x1−x0, ∂r/∂x0 = −1 → ∇_0 U = −dU/dr
    // F0 = −∇_0 U = dU/dr < 0. Good.

    auto f = dimer(r);
    f.meta.get(kEnergy) = 0;
    f.span(kAtom_fx)[0] = f.span(kAtom_fy)[0] = f.span(kAtom_fz)[0] = 0;
    f.span(kAtom_fx)[1] = f.span(kAtom_fy)[1] = f.span(kAtom_fz)[1] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairYukawa yuk(A, kappa, rc);
    yuk.build({ctx, f});
    yuk.launch({ctx, f, 0, 0});

    EXPECT_NEAR(f.meta.get(kEnergy), U, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], dUdr, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -dUdr, 1e-12);
    (void)F0x;
    yuk.destroy({ctx, f});
}

// ── Virial and requests ──────────────────────────────────────────────────

namespace
{
constexpr double kYukA = 10.0;    // [eV Å]
constexpr double kYukKappa = 0.5; // [Å⁻¹]
} // namespace

TEST(PairYukawa, LaunchVirialMatchesPairSum)
{
    cpu::Frame f = pot_test::cluster(1.0);
    cpu::PairYukawa yuk{kYukA, kYukKappa, pot_test::kVirialCutoff};
    pot_test::expect_virial_matches_pair_sum(
        yuk, f, pot_test::kVirialCutoff,
        [&](int, int, double r2) {
            const double r = std::sqrt(r2);
            const double ex = std::exp(-kYukKappa * r);
            // U = A e^{−κr}/r → dU/dr = −A e^{−κr} (κ/r + 1/r²)
            const double dUdr = -kYukA * ex * (kYukKappa / r + 1.0 / r2);
            return -dUdr / r;
        },
        1.0);
}

TEST(PairYukawa, LaunchVirialTraceIsMinusThreeVdEdV)
{
    pot_test::expect_virial_trace_is_minus_three_v_dedv(
        [] { return cpu::PairYukawa{kYukA, kYukKappa, pot_test::kVirialCutoff}; },
        [](double l) { return pot_test::cluster(l); }, 1.0);
}

TEST(PairYukawa, LaunchAppliesForceAndStressRequestsIndependently)
{
    pot_test::expect_force_and_stress_requests_independent(cpu::PairYukawa{kYukA, kYukKappa, pot_test::kVirialCutoff});
}
