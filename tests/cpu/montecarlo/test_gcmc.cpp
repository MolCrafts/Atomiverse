/// @file tests/cpu/montecarlo/test_gcmc.cpp
/// @brief Unit tests of `cpu::mc::GcmcMetropolis` (cpu/montecarlo/gcmc.h),
///        the μVT `OutcomePolicy`: constructor guards, Λ³ set by `on_start`
///        in the run's units, and the deterministic branches of
///        `after_stages` driven directly with a hand-built `LoopState` — no
///        driver run.

#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>

#include "atomiverse/core/random.h"
#include "atomiverse/core/units.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/gcmc.h"
#include "atomiverse/cpu/montecarlo/transaction.h"

#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using Verb = cpu::mc::Transaction::Verb;
using atv_test::montecarlo::PolicyHarness;

TEST(GcmcMetropolis, ConstructorRejectsInvalidArguments)
{
    std::mt19937_64 rng(1u);
    EXPECT_THROW((cpu::mc::GcmcMetropolis{0.0, 0.0, 1.0, rng}), std::invalid_argument);
    EXPECT_THROW((cpu::mc::GcmcMetropolis{300.0, 0.0, -1.0, rng}), std::invalid_argument);
}

TEST(GcmcMetropolis, OnStartSetsLambdaCubedInRunUnits)
{
    // Λ is set when the chain starts, in the run's units (lj, then real).
    for (const char* style : {"lj", "real"})
    {
        PolicyHarness h;
        h.ctx.units = units::from_style(style);
        cpu::mc::GcmcMetropolis p{120.0, 0.0, 39.948, h.rng};
        p.on_start(h.state());
        const double lam = units::lambda_thermal(39.948, 120.0, units::from_style(style));
        EXPECT_DOUBLE_EQ(p.lambda_cubed(), lam * lam * lam) << style;
    }
}

TEST(GcmcMetropolis, AfterStagesCommitsDownhillDisplacement)
{
    PolicyHarness h;
    cpu::mc::GcmcMetropolis p{120.0, 0.0, 39.948, h.rng};
    h.frame.meta.get(ATV::kEnergy) = -1.0;
    p.on_start(h.state());
    h.frame.meta.get(ATV::kEnergy) = -1.5; // dE < 0
    h.stamp(Verb::Displace);
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
    EXPECT_EQ(p.current_energy(), -1.5); // reference moved to the trial
}

TEST(GcmcMetropolis, AfterStagesCommitsInsertionWhenVolumePrefactorDominates)
{
    // dE = 0, μ = 0: arg = −ln(V / (Λ³·N_new)). V >> Λ³·N_new ⇒ arg < 0 ⇒
    // deterministic commit, no RNG draw.
    PolicyHarness h;
    cpu::mc::GcmcMetropolis p{120.0, 0.0, 39.948, h.rng};
    h.frame.meta.get(ATV::kEnergy) = 0.0;
    p.on_start(h.state());
    h.stamp(Verb::Insert); // trial frame already holds N+1 = 4 atoms
    h.txn.set_exchange_mass(39.948);
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
}

TEST(GcmcMetropolis, AfterStagesRejectsHopelessInsertion)
{
    // lj units (boltz = 1): μ = −1000 at T = 1 gives βμ = −1000, so
    // exp(-arg) ≈ 0 and every trial is rejected.
    PolicyHarness h;
    cpu::mc::GcmcMetropolis p{1.0, -1000.0, 1.0, h.rng};
    h.frame.meta.get(ATV::kEnergy) = 0.0;
    p.on_start(h.state());
    h.stamp(Verb::Insert);
    h.txn.set_exchange_mass(1.0);
    for (int k = 0; k < 100; ++k)
        EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
}

TEST(GcmcMetropolis, AfterStagesRejectsMismatchedExchangeMass)
{
    PolicyHarness h;
    cpu::mc::GcmcMetropolis policy{120.0, 0.0, 39.948, h.rng};
    policy.on_start(h.state());
    h.stamp(Verb::Insert);
    h.txn.set_exchange_mass(1.0);
    EXPECT_THROW(policy.after_stages(h.state()), std::invalid_argument);
}

TEST(GcmcMetropolis, AfterStagesCommitsDeletionWhenLambdaPrefactorDominates)
{
    // dE = 0, μ = 0: arg = −ln(Λ³·N_old / V). Make the box tiny so
    // Λ³·N_old > V ⇒ deterministic commit. lj units: m = T = 1 gives
    // Λ³ = (2π)^(-3/2) ≈ 0.063, and Λ³·5 / 0.1³ ≈ 317.
    PolicyHarness h;
    h.frame.box.set_cell(Mat3::diagonal(0.1, 0.1, 0.1));
    cpu::mc::GcmcMetropolis p{1.0, 0.0, 1.0, h.rng};
    h.frame.meta.get(ATV::kEnergy) = 0.0;
    p.on_start(h.state());
    h.stamp(Verb::Delete);
    h.txn.set_exchange_mass(1.0);
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
}

TEST(GcmcMetropolis, AfterStagesRejectsVolumeVerb)
{
    PolicyHarness h;
    cpu::mc::GcmcMetropolis p{120.0, 0.0, 39.948, h.rng};
    p.on_start(h.state());
    h.stamp(Verb::Box);
    EXPECT_THROW(p.after_stages(h.state()), std::runtime_error);
}

TEST(GcmcMetropolis, AfterStagesUsesGuestPopulationOnceInEachDirection)
{
    // Frenkel & Smit §5.6.1, T=m=1, V=512, zV=4. Insert into one guest and
    // one host or delete from two guests and one host. Bracket the same draw.
    for (const auto verb : {Verb::Insert, Verb::Delete})
    {
        for (const double factor : {0.99, 1.01})
        {
            PolicyHarness h;
            h.ctx.units = units::from_style("lj");
            h.frame.box.set_cell(Mat3::diagonal(8, 8, 8));
            const bool insert = verb == Verb::Insert;
            h.frame.set_nlocal(insert ? 2 : 3);
            cpu::mc::GcmcMetropolis policy{1, -7.608845863533635, 1, h.rng};
            h.frame.meta.get(kEnergy) = 0;
            policy.on_start(h.state());
            h.stamp(verb);
            h.txn.set_exchange_mass(1);
            h.txn.set_log_proposal_ratio(std::log(insert ? 1.5 : 2.0 / 3));
            h.frame.set_nlocal(insert ? 3 : 2);
            auto reference = h.rng;
            const double draw = random::UniformReal{}(reference);
            const double prefactor = insert ? 4.0 / 2 : 2.0 / 4;
            h.frame.meta.get(kEnergy) = std::log(prefactor / (draw * factor));
            EXPECT_EQ(policy.after_stages(h.state()), factor > 1 ? Outcome::Commit : Outcome::Rollback);
        }
    }
}
