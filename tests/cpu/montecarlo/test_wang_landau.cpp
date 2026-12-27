#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "atomiverse/cpu/montecarlo/wang_landau.h"
#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using cpu::mc::WangLandau;
using Verb = cpu::mc::Transaction::Verb;
using atv_test::montecarlo::PolicyHarness;

TEST(WangLandau, ConstructorRejectsInvalidWindowOrSchedule) {
    EXPECT_THROW((WangLandau{0, 1, 2, 1, .5, 1, 1, -1}), std::invalid_argument);
    constexpr double inf = std::numeric_limits<double>::infinity();
    EXPECT_THROW((WangLandau{0, inf, 1}), std::invalid_argument);
    EXPECT_THROW((WangLandau{1, 1, 2}), std::invalid_argument);
    EXPECT_THROW((WangLandau{0, 1, 0}), std::invalid_argument);
    EXPECT_THROW((WangLandau{0, std::nextafter(0., 1.), 2}),
                 std::invalid_argument);
    EXPECT_THROW((WangLandau{0, 1, 2, inf}), std::invalid_argument);
    EXPECT_THROW((WangLandau{0, 1, 2, 1, 0}), std::invalid_argument);
    EXPECT_THROW((WangLandau{0, 1, 2, 1, 1}), std::invalid_argument);
    for (double f : {0., 1.1})
        EXPECT_THROW((WangLandau{0, 1, 2, 1, .5, f}), std::invalid_argument);
    EXPECT_THROW((WangLandau{0, 1, 2, 1, .5, 1, 0}), std::invalid_argument);
}

TEST(WangLandau, OnStartSeedsHalfOpenBinWithoutVisit) {
    PolicyHarness h;
    WangLandau p{-1, 1, 2};
    auto& energy = h.frame.meta.get(kEnergy);
    for (double e : {-1., -1.e-8, 0., .99}) {
        energy = e;
        p.on_start(h.state());
        EXPECT_EQ(p.current_bin(), e >= 0);
        EXPECT_EQ(p.histogram(), (std::vector<BigInt>{0, 0}));
    }
    const auto check_edge = [&](double lower, double upper, int bins,
                                int edge) {
        WangLandau window{lower, upper, bins};
        for (double e : {std::nextafter(1., 0.), 1., std::nextafter(1., 2.)}) {
            energy = e;
            window.on_start(h.state());
            EXPECT_EQ(window.current_bin(), edge - (e < 1.));
        }
    };
    check_edge(-24, 26, 22, 11);
    check_edge(-24, 26, 44, 22);
    check_edge(1 - 5 * 0x1p50, 1 + 5 * 0x1p50, 8198, 4099);
    check_edge(1 - 0x1p51, 1 + 0x1p52, 12297, 4099);
    for (double e : {-2., 1., std::nan("")}) {
        energy = e;
        EXPECT_THROW(p.on_start(h.state()), std::invalid_argument);
    }
}

TEST(WangLandau, AfterStagesRejectsInvalidTrialsWithoutVisits) {
    PolicyHarness h;
    WangLandau p{0, 2, 2};
    h.frame.meta.get(kEnergy) = 0;
    p.on_start(h.state());
    for (auto v : {Verb::Box, Verb::Insert, Verb::Delete}) {
        h.stamp(v);
        EXPECT_THROW(p.after_stages(h.state()), std::invalid_argument);
    }
    h.stamp(Verb::Displace);
    h.txn.log_proposal_ratio.reset();
    EXPECT_THROW(p.after_stages(h.state()), std::invalid_argument);
    h.stamp(Verb::Displace);
    h.frame.meta.get(kEnergy) = std::nan("");
    EXPECT_THROW(p.after_stages(h.state()), std::invalid_argument);
    EXPECT_EQ(p.histogram(), (std::vector<BigInt>{0, 0}));
    EXPECT_EQ(p.log_dos(), (std::vector<double>{0, 0}));
}

TEST(WangLandau, AfterStagesCountsRejectionsAtOccupiedBinAndUsesProposalRatio) {
    PolicyHarness h;
    WangLandau p{0, 2, 2, 1000, 1, .8, 1};
    auto& e = h.frame.meta.get(kEnergy);
    e = 0;
    p.on_start(h.state());
    h.stamp(Verb::None);
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
    h.stamp(Verb::Displace);
    e = 2;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
    e = 1;
    h.txn.log_proposal_ratio = -std::numeric_limits<double>::infinity();
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
    h.txn.log_proposal_ratio = -4000;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
    EXPECT_EQ(p.histogram(), (std::vector<BigInt>{4, 0}));
    EXPECT_EQ(p.refinements(), 0);
    h.stamp(Verb::Displace);
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
    e = 0;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Rollback);
    EXPECT_EQ(p.current_bin(), 1);
    EXPECT_EQ(p.log_dos(), (std::vector<double>{4000, 2000}));
    EXPECT_EQ(p.refinements(), 0);
    h.txn.log_proposal_ratio = 2000;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
}

TEST(WangLandau, AfterStagesRefinesAtIntervalAndFreezesWeightsOnly) {
    PolicyHarness h;
    WangLandau p{0, 2, 2, 1, .5, 1, 4};
    auto& e = h.frame.meta.get(kEnergy);
    e = 0;
    p.on_start(h.state());
    h.stamp(Verb::Displace);
    for (int i : {0, 1, 1}) {
        e = i;
        EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
        EXPECT_FALSE(p.complete());
    }
    e = 0;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
    EXPECT_TRUE(p.complete());
    EXPECT_EQ(p.log_factor(), .5);
    EXPECT_EQ(p.refinements(), 1);
    e = 1;
    EXPECT_EQ(p.after_stages(h.state()), Outcome::Commit);
    EXPECT_EQ(p.current_bin(), 1);
    EXPECT_EQ(p.histogram(), (std::vector<BigInt>{0, 0}));
    EXPECT_EQ(p.log_dos(), (std::vector<double>{2, 2}));
}

TEST(WangLandau, AfterStagesScalesStageLengthWithLogFactor) {
    PolicyHarness h;
    WangLandau p{0, 1, 1, 1, .25, 1, 1, 1};
    h.frame.meta.get(kEnergy) = 0;
    p.on_start(h.state());
    h.stamp(Verb::Displace);
    p.after_stages(h.state());
    EXPECT_EQ(p.refinements(), 1);
    p.after_stages(h.state());
    EXPECT_FALSE(p.complete());
    p.after_stages(h.state());
    EXPECT_TRUE(p.complete());
    EXPECT_EQ(p.log_dos()[0], 2);
}
