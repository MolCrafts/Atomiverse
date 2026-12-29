/// @file tests/cpu/potentials/test_pair_buck.cpp
/// @brief Unit tests of `cpu::PairBuck` (cpu/potentials/pair_buck.h): energy
///        and force against the analytic shifted form, validation, the virial
///        (`pair_virial_helpers.h`) and the force/stress requests.
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_buck.h"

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

double U_un(double A, double rho, double C, double r) { return A * std::exp(-r / rho) - C / std::pow(r, 6); }

double dUdr(double A, double rho, double C, double r)
{
    return -A / rho * std::exp(-r / rho) + 6.0 * C / std::pow(r, 7);
}

} // namespace

TEST(PairBuck, LaunchMatchesAnalyticShiftedEnergyAndForce)
{
    const double A = 1000.0;
    const double rho = 0.3;
    const double C = 50.0;
    const double rc = 8.0;
    const double r = 2.5;
    const double U = U_un(A, rho, C, r) - U_un(A, rho, C, rc);
    const double du = dUdr(A, rho, C, r);
    // F0x = dUdr (see PairYukawa / compute sign convention)

    auto f = dimer(r);
    f.meta.get(kEnergy) = 0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairBuck buck(A, rho, C, rc);
    buck.build({ctx, f});
    buck.launch({ctx, f, 0, 0});

    EXPECT_NEAR(f.meta.get(kEnergy), U, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], du, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[1], -du, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fy)[0], 0.0, 1e-15);
    EXPECT_NEAR(f.span(kAtom_fz)[0], 0.0, 1e-15);
    buck.destroy({ctx, f});
}

TEST(PairBuck, LaunchEnergyVanishesAtCutoff)
{
    const double A = 1000.0;
    const double rho = 0.3;
    const double C = 50.0;
    const double rc = 8.0;
    // Place pair just inside cutoff — energy should approach 0 from above/below
    const double r = rc - 1e-6;
    const double U = U_un(A, rho, C, r) - U_un(A, rho, C, rc);

    auto f = dimer(r);
    f.meta.get(kEnergy) = 0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairBuck buck(A, rho, C, rc);
    buck.build({ctx, f});
    buck.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), U, 1e-12);
    EXPECT_LT(std::fabs(f.meta.get(kEnergy)), 1e-6);
    buck.destroy({ctx, f});
}

TEST(PairBuck, ConstructorRejectsInvalidParams)
{
    EXPECT_THROW(cpu::PairBuck(1.0, 0.0, 1.0, 5.0), std::invalid_argument);
    EXPECT_THROW(cpu::PairBuck(1.0, 0.3, 1.0, 0.0), std::invalid_argument);
    EXPECT_THROW(cpu::PairBuck(-1.0, 0.3, 1.0, 5.0), std::invalid_argument);
    EXPECT_THROW(cpu::PairBuck(1.0, 0.3, -1.0, 5.0), std::invalid_argument);
}

TEST(PairBuck, NameIsBuck)
{
    cpu::PairBuck buck(1.0, 0.3, 1.0, 5.0);
    EXPECT_EQ(buck.name(), "buck");
}

TEST(PairBuck, AsNeighborConsumerReportsCutoff)
{
    cpu::PairBuck buck(1.0, 0.3, 1.0, 5.0);
    ASSERT_NE(buck.as_neighbor_consumer(), nullptr);
    EXPECT_EQ(buck.as_neighbor_consumer()->neighbor_cutoff(), buck.pair_cutoff());
}

// ── Virial and requests ──────────────────────────────────────────────────

namespace
{
constexpr double kBuckA = 100.0; // [eV]
constexpr double kBuckRho = 0.3; // [Å]
constexpr double kBuckC = 5.0;   // [eV Å⁶]
} // namespace

TEST(PairBuck, LaunchVirialMatchesPairSum)
{
    cpu::Frame f = pot_test::cluster(1.0);
    cpu::PairBuck buck{kBuckA, kBuckRho, kBuckC, pot_test::kVirialCutoff};
    pot_test::expect_virial_matches_pair_sum(
        buck, f, pot_test::kVirialCutoff,
        [&](int, int, double r2) {
            const double r = std::sqrt(r2);
            const double r6 = r2 * r2 * r2;
            // dU/dr = −(A/ρ) e^{−r/ρ} + 6C/r⁷
            const double dUdr = -kBuckA / kBuckRho * std::exp(-r / kBuckRho) + 6.0 * kBuckC / (r6 * r);
            return -dUdr / r;
        },
        1.0);
}

TEST(PairBuck, LaunchAppliesForceAndStressRequestsIndependently)
{
    pot_test::expect_force_and_stress_requests_independent(
        cpu::PairBuck{kBuckA, kBuckRho, kBuckC, pot_test::kVirialCutoff});
}
