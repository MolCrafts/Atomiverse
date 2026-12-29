/// @file tests/cpu/driver/test_outcome_policy.cpp
/// @brief Unit tests for `cpu::Metropolis`, the NVT and semigrand `OutcomePolicy`
///        (`include/atomiverse/cpu/driver/outcome_policy.h`).
///
/// `after_stages()` is called directly against a hand-built `LoopState`; no
/// driver runs.
///
/// The contract under test is the **verb** contract. `Metropolis` holds N and V fixed. Without
/// chemical work, `exp(-βΔE)` is the whole
/// acceptance rule only for a `Displace` proposal. A `Box` / `Insert` /
/// `Delete` trial carries the volume and particle-number prefactors that
/// `NptMetropolis` and `GcmcMetropolis` supply; judging one by `exp(-βΔE)`
/// alone samples no defined ensemble at all, so it must throw, as both
/// siblings do for the verbs they do not implement.

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>

#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/driver/outcome_policy.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/transaction.h"
#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using Verb = cpu::mc::Transaction::Verb;

namespace
{

using atv_test::montecarlo::PolicyHarness;

bool message_mentions(const std::runtime_error& e, const std::string& needle)
{
    return std::string(e.what()).find(needle) != std::string::npos;
}

} // namespace

// ── cpu::Metropolis — the canonical (NVT) verb contract ────────────────────

TEST(Metropolis, AfterStagesRejectsForeignVerbNamingItsPolicy)
{
    // An NPT (Box) or muVT (Insert) trial judged by exp(-beta dE) alone
    // samples no defined ensemble: reject it even when its energy change is
    // downhill, and name the setter of the policy that owns the verb.
    struct Case
    {
        Verb verb;
        const char* setter;
    };
    for (const Case c : {Case{Verb::Box, "set_npt"}, Case{Verb::Insert, "set_gcmc"}})
    {
        SCOPED_TRACE(c.setter);
        PolicyHarness h;
        cpu::Metropolis p{300.0, h.rng};
        h.frame.meta.get(ATV::kEnergy) = 0.0;
        p.on_start(h.state());
        if (c.verb == Verb::Box) // the trial box, as VolumeMove leaves it
            h.frame.box.scale_isotropic(1.05);
        h.frame.meta.get(ATV::kEnergy) = -1.0;
        h.stamp(c.verb);
        try
        {
            p.after_stages(h.state());
            FAIL() << "expected throw — NVT Metropolis has no rule for this "
                      "verb";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_TRUE(message_mentions(e, c.setter)) << e.what();
        }
    }
}

TEST(Metropolis, AfterStagesCommitsDownhillDisplace)
{
    // Guard on the fix: the verb check must reject foreign verbs, not every
    // verb. A downhill displacement is a deterministic commit.
    PolicyHarness h;
    cpu::Metropolis p{300.0, h.rng};
    h.frame.meta.get(ATV::kEnergy) = -1.0;
    p.on_start(h.state());
    h.frame.meta.get(ATV::kEnergy) = -1.5; // dE < 0
    h.stamp(Verb::Displace);
    const auto before = h.rng;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
    EXPECT_EQ(h.rng, before);
    EXPECT_EQ(p.current_energy(), -1.5);
}

TEST(Metropolis, AfterStagesDisposesOfEmptyProposal)
{
    // The other half of the empty-cell path: a Mover with nothing to propose
    // stamps `Verb::None` (TranslateMove on nlocal() == 0, InsertDeleteMove
    // deleting from N == 0). The canonical policy owns that verb and must
    // dispose of the trial without a Boltzmann draw — never throw on it.
    PolicyHarness h;
    cpu::Metropolis p{300.0, h.rng};
    h.frame.meta.get(ATV::kEnergy) = -1.0;
    p.on_start(h.state());
    h.stamp(Verb::None);
    const auto before = h.rng;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
    EXPECT_EQ(h.rng, before);
    EXPECT_EQ(p.attempts(), 1);
    EXPECT_EQ(p.accepts(), 0);
}

TEST(Metropolis, AfterStagesUsesLastAcceptedEnergyForUphillTrials)
{
    PolicyHarness h;
    cpu::Metropolis policy{1.0, h.rng};
    h.frame.meta.set(kEnergy, -3.0);
    policy.on_start(h.state());
    h.stamp(Verb::Displace);

    // In LJ units each +1 trial has probability exp(-1). Replay just the
    // uniforms to check one draw per attempt and promotion only on commit.
    auto replay = h.rng;
    double current = -3.0;
    int accepted = 0;
    for (int i = 0; i < 16; ++i)
    {
        h.frame.meta.set(kEnergy, current + 1);
        const bool commit = std::uniform_real_distribution<double>{}(replay) < std::exp(-1.0);
        EXPECT_EQ(policy.after_stages(h.state(i)), commit ? Outcome::Commit : Outcome::Rollback);
        if (commit)
        {
            ++current;
            ++accepted;
        }
        EXPECT_EQ(policy.current_energy(), current);
        EXPECT_EQ(policy.attempts(), i + 1);
        EXPECT_EQ(policy.accepts(), accepted);
        EXPECT_EQ(h.rng, replay);
    }
    EXPECT_GT(accepted, 0);
    EXPECT_LT(accepted, 16);
}

TEST(Metropolis, AfterStagesRequiresAndAppliesProposalRatio)
{
    PolicyHarness h;
    cpu::Metropolis policy{1.0, h.rng};
    h.frame.meta.set(kEnergy, 0.0);
    policy.on_start(h.state());
    h.stamp(Verb::Displace);
    h.frame.meta.set(kEnergy, 1000.0);
    h.txn.begin(Verb::Displace, h.frame);
    EXPECT_THROW(policy.after_stages(h.state()), std::invalid_argument);

    // The positive proposal correction outweighs the uphill energy change.
    h.txn.set_log_proposal_ratio(1001.0);
    EXPECT_EQ(policy.after_stages(h.state()), Outcome::Commit);

    h.frame.meta.set(kEnergy, 0.0);
    h.txn.set_log_proposal_ratio(-std::numeric_limits<double>::infinity());
    EXPECT_EQ(policy.after_stages(h.state()), Outcome::Rollback);
}

TEST(Metropolis, ConstructorRejectsNonfiniteChemicalPotential)
{
    PolicyHarness h;
    EXPECT_THROW((cpu::Metropolis{1., h.rng, std::numeric_limits<double>::infinity()}), std::invalid_argument);
    EXPECT_THROW((cpu::Metropolis{1., h.rng, std::numeric_limits<double>::quiet_NaN()}), std::invalid_argument);
}

TEST(Metropolis, AfterStagesDistinguishesZeroChemicalPotentialFromNvt)
{
    PolicyHarness h;
    h.stamp(Verb::AtoB);
    cpu::Metropolis nvt(1., h.rng);
    EXPECT_THROW(nvt.after_stages(h.state()), std::runtime_error);
    cpu::Metropolis semigrand(1., h.rng, 0.);
    semigrand.on_start(h.state());
    const auto rng = h.rng;
    EXPECT_EQ(semigrand.after_stages(h.state()), Outcome::Commit);
    EXPECT_EQ(h.rng, rng);
}

TEST(Metropolis, AfterStagesUsesSignedChemicalWorkAndKeepsPhysicalEnergy)
{
    // Shifted LJ pair at r² = 29/16, sigma = 1, cutoff = 2.5,
    // epsilon_A = 1, epsilon_B = 0.5. At T*=1 and Δμ = ΔU ± ln 4
    // the favoured flip always commits and its reverse has probability 1/4.
    constexpr double a = -0.5426398616709398;
    constexpr double b = -0.2713199308354699;
    for (const bool forward : {true, false})
    {
        PolicyHarness h;
        h.ctx.units = units::from_style("lj");
        cpu::Metropolis p(1., h.rng, b - a + (forward ? 1. : -1.) * std::log(4.));
        auto replay = h.rng;
        auto& energy = h.frame.meta.get(kEnergy);
        energy = forward ? a : b;
        p.on_start(h.state());
        for (int trial = 0; trial < 32; ++trial)
        {
            const double previous = p.current_energy();
            const bool to_b = previous == a;
            h.stamp(to_b ? Verb::AtoB : Verb::BtoA);
            energy = to_b ? b : a;
            const bool accept = to_b == forward || std::uniform_real_distribution<double>{}(replay) < 0.25;
            EXPECT_EQ(p.after_stages(h.state()), accept ? Outcome::Commit : Outcome::Rollback);
            EXPECT_DOUBLE_EQ(p.current_energy(), accept ? energy : previous);
        }
        EXPECT_EQ(h.rng, replay);
        EXPECT_EQ(p.attempts(), 32);
        EXPECT_GT(p.accepts(), 1);
        EXPECT_LT(p.accepts(), p.attempts());
    }
}
