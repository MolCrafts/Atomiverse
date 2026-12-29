/// @file tests/cpu/potentials/test_pair_wca.cpp
/// @brief Unit tests of `cpu::PairWCA` (cpu/potentials/pair_wca.h): the
///        cutoff at 2^{1/6} σ, the repulsive core, the virial
///        (`pair_virial_helpers.h`) and the force/stress requests.
#include <gtest/gtest.h>

#include <cmath>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/pair_wca.h"

#include "cpu/neighbor/all_pairs_list.h"
#include "cpu/potentials/pair_virial_helpers.h"

using namespace ATV;

namespace pot_test = atv_test::potentials;

TEST(PairWCA, LaunchGivesZeroEnergyAndForceAtCutoff)
{
    const double eps = 1.0;
    const double sigma = 1.0;
    const double rc = std::pow(2.0, 1.0 / 6.0) * sigma;
    cpu::Frame f(2);
    f.span(kAtom_x)[0] = 0;
    f.span(kAtom_y)[0] = 0;
    f.span(kAtom_z)[0] = 0;
    f.span(kAtom_x)[1] = rc;
    f.span(kAtom_y)[1] = 0;
    f.span(kAtom_z)[1] = 0;
    f.span(kAtom_mass)[0] = f.span(kAtom_mass)[1] = 1.0;
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_tag)[1] = 2;
    f.box = cpu::Box::cubic(50.0);
    f.meta.get(kEnergy) = 0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairWCA wca(eps, sigma);
    wca.build({ctx, f});
    wca.launch({ctx, f, 0, 0});
    EXPECT_NEAR(f.meta.get(kEnergy), 0.0, 1e-12);
    EXPECT_NEAR(f.span(kAtom_fx)[0], 0.0, 1e-10);
    wca.destroy({ctx, f});
}

TEST(PairWCA, LaunchIsRepulsiveInsideCutoff)
{
    const double eps = 1.0;
    const double sigma = 1.0;
    const double r = 0.95;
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
    f.meta.get(kEnergy) = 0;
    for (int i = 0; i < 2; ++i)
        f.span(kAtom_fx)[i] = f.span(kAtom_fy)[i] = f.span(kAtom_fz)[i] = 0;

    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(f.nlocal());
    ctx.md.pair_list = &pairs;
    cpu::PairWCA wca(eps, sigma);
    wca.build({ctx, f});
    wca.launch({ctx, f, 0, 0});
    EXPECT_GT(f.meta.get(kEnergy), 0.0);
    EXPECT_LT(f.span(kAtom_fx)[0], 0.0); // atom 0 pushed left
    EXPECT_GT(f.span(kAtom_fx)[1], 0.0);
    wca.destroy({ctx, f});
}

// ── Virial and requests ──────────────────────────────────────────────────
//
// The cutoff is not a free parameter: r_c = 2^{1/6} σ, where both the energy
// and the force vanish. The reference sum uses the same r_c.

namespace
{
constexpr double kWcaEps = 0.05;  // [eV]
constexpr double kWcaSigma = 3.4; // [Å]
double wca_cutoff() { return std::pow(2.0, 1.0 / 6.0) * kWcaSigma; }
} // namespace

TEST(PairWCA, LaunchVirialMatchesPairSum)
{
    cpu::Frame f = pot_test::cluster(1.0);
    cpu::PairWCA wca{kWcaEps, kWcaSigma};
    const double sig2 = kWcaSigma * kWcaSigma;
    pot_test::expect_virial_matches_pair_sum(
        wca, f, wca_cutoff(),
        [&](int, int, double r2) {
            const double s2 = sig2 / r2;
            const double s6 = s2 * s2 * s2;
            return 24.0 * kWcaEps / r2 * (2.0 * s6 * s6 - s6);
        },
        1.0);
}

TEST(PairWCA, LaunchVirialTraceIsMinusThreeVdEdV)
{
    pot_test::expect_virial_trace_is_minus_three_v_dedv([] { return cpu::PairWCA{kWcaEps, kWcaSigma}; },
                                                        [](double l) { return pot_test::cluster(l); }, 1.0);
}

TEST(PairWCA, LaunchAppliesForceAndStressRequestsIndependently)
{
    pot_test::expect_force_and_stress_requests_independent(cpu::PairWCA{kWcaEps, kWcaSigma});
}
