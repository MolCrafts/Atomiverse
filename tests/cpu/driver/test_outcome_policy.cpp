/// @file tests/cpu/driver/test_outcome_policy.cpp
/// @brief Unit tests for `cpu::Metropolis`, the NVT `OutcomePolicy`
///        (`include/atomiverse/cpu/driver/outcome_policy.h`).
///
/// True unit tests: `after_stages()` is called directly against a hand-built
/// `LoopState`, exactly as the sibling policies are exercised in
/// tests/cpu/montecarlo/test_ensemble_policies.cpp. No driver run — a full
/// `cpu::mc::MC::run()` is an end-to-end path and belongs to
/// `regressions/mc/`, not to this ms-scale suite.
///
/// The contract under test is the **verb** contract. `Metropolis` implements
/// one ensemble (canonical, fixed N and V), so `exp(-βΔE)` is the whole
/// acceptance rule only for a `Displace` proposal. A `Box` / `Insert` /
/// `Delete` trial carries the volume and particle-number prefactors that
/// `NptMetropolis` and `GcmcMetropolis` supply; judging one by `exp(-βΔE)`
/// alone samples no defined ensemble at all, so it must throw rather than
/// silently accept — the same guard both siblings already have
/// (npt_mc.h:90, gcmc.h:104).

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

using namespace ATV;
using Verb = cpu::mc::Transaction::Verb;

namespace {

/// @brief Minimal harness owning everything a `LoopState` borrows.
struct PolicyHarness {
    cpu::Frame frame{4};
    cpu::Context ctx{};
    cpu::mc::Transaction txn{};
    ConvergenceMetrics metrics{};
    std::mt19937_64 rng{99u};

    PolicyHarness() {
        frame.box.set_cell(Mat3::diagonal(20.0, 20.0, 20.0));
        ctx.mc.proposal = &txn;
        ctx.mc.rng = &rng;
    }

    cpu::LoopState state(int iteration = 0) const {
        return cpu::LoopState{iteration, frame, ctx, metrics};
    }

    void stamp(Verb v) {
        txn.verb = v;
        txn.log_proposal_ratio = 0.0;
    }
};

bool message_mentions(const std::runtime_error& e, const std::string& needle) {
    return std::string(e.what()).find(needle) != std::string::npos;
}

} // namespace

// ── cpu::Metropolis — the canonical (NVT) verb contract ────────────────────

TEST(Metropolis, AfterStagesRejectsForeignVerbNamingItsPolicy) {
    // An NPT (Box) or muVT (Insert) trial judged by exp(-beta dE) alone
    // samples no defined ensemble: reject it even when its energy change is
    // downhill, and name the setter of the policy that owns the verb.
    struct Case {
        Verb verb;
        const char* setter;
    };
    for (const Case c :
         {Case{Verb::Box, "set_npt"}, Case{Verb::Insert, "set_gcmc"}}) {
        SCOPED_TRACE(c.setter);
        PolicyHarness h;
        cpu::Metropolis p{300.0, h.rng};
        h.frame.meta.get(ATV::kEnergy) = 0.0;
        p.on_start(h.state());
        if (c.verb == Verb::Box) // the trial box, as VolumeMove leaves it
            h.frame.box.scale_isotropic(1.05);
        h.frame.meta.get(ATV::kEnergy) = -1.0;
        h.stamp(c.verb);
        try {
            p.after_stages(h.state());
            FAIL() << "expected throw — NVT Metropolis has no rule for this "
                      "verb";
        } catch (const std::runtime_error& e) {
            EXPECT_TRUE(message_mentions(e, c.setter)) << e.what();
        }
    }
}

TEST(Metropolis, AfterStagesCommitsDownhillDisplace) {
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

TEST(Metropolis, AfterStagesDisposesOfEmptyProposal) {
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

TEST(Metropolis, AfterStagesUsesLastAcceptedEnergyForUphillTrials) {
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
    for (int i = 0; i < 16; ++i) {
        h.frame.meta.set(kEnergy, current + 1);
        const bool commit =
            std::uniform_real_distribution<double>{}(replay) < std::exp(-1.0);
        EXPECT_EQ(policy.after_stages(h.state(i)),
                  commit ? Outcome::Commit : Outcome::Rollback);
        if (commit) {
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

TEST(Metropolis, AfterStagesRequiresAndAppliesProposalRatio) {
    PolicyHarness h;
    cpu::Metropolis policy{1.0, h.rng};
    h.frame.meta.set(kEnergy, 0.0);
    policy.on_start(h.state());
    h.stamp(Verb::Displace);
    h.frame.meta.set(kEnergy, 1000.0);
    h.txn.log_proposal_ratio.reset();
    EXPECT_THROW(policy.after_stages(h.state()), std::invalid_argument);

    // The positive proposal correction outweighs the uphill energy change.
    h.txn.log_proposal_ratio = 1001.0;
    EXPECT_EQ(policy.after_stages(h.state()), Outcome::Commit);

    h.frame.meta.set(kEnergy, 0.0);
    h.txn.log_proposal_ratio = -std::numeric_limits<double>::infinity();
    EXPECT_EQ(policy.after_stages(h.state()), Outcome::Rollback);
}
