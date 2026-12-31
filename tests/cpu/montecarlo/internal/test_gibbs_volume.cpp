#include "atomiverse/core/random.h"
#include "atomiverse/cpu/montecarlo/internal/gibbs_volume.h"
#include "cpu/montecarlo/mc_test_helpers.h"

#include <gtest/gtest.h>
#include <limits>

namespace
{
using namespace ATV;
using atv_test::montecarlo::MoverHarness;
using cpu::mc::internal::GibbsVolumeMove;
using Verb = cpu::mc::Transaction::Verb;

TEST(GibbsVolumeMove, ConstructorRejectsInvalidHalfWidth)
{
    cpu::Frame second;
    std::optional<double> delta;
    for (const double width :
         {0., -1., std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW((GibbsVolumeMove{second, delta, width}), std::invalid_argument);
}

TEST(GibbsVolumeMove, LaunchPreservesFractionalPositionsAndUsesBothPopulations)
{
    MoverHarness a{2};
    MoverHarness b{3};
    auto cell = Mat3::diagonal(8, 8, 8);
    cell(0, 1) = 1.5;
    cell(1, 2) = -2;
    a.frame.box.set_cell(cell);
    a.frame.span(kAtom_image)(1, 0) = 5;
    b.frame.span(kAtom_vz)[1] = 7;
    const auto first = a.frame;
    const auto second = b.frame;
    a.rng.seed(3);
    a.txn.reserve_rows(a.frame, a.frame.nlocal());
    std::optional<double> delta;
    GibbsVolumeMove move(b.frame, delta, 400);
    move.launch(a.launch());

    // Offline mt19937_64(3), delta=400*(2u-1). Panagiotopoulos (1987),
    // doi:10.1080/00268978700101491. J=(1+delta/512)^2 (1-delta/1000)^3.
    ASSERT_EQ(a.txn.verb(), Verb::Box);
    ASSERT_TRUE(delta);
    EXPECT_NEAR(*delta, 47.012791698543225, 1e-12);
    EXPECT_NEAR(a.frame.box.volume(), 559.0127916985432, 1e-12);
    EXPECT_NEAR(b.frame.box.volume(), 952.9872083014568, 1e-12);
    EXPECT_NEAR(std::exp(a.txn.require_log_proposal_ratio()), 1.031726970038908, 1e-12);
    EXPECT_EQ(a.frame.span(kAtom_image)(1, 0), 5);
    EXPECT_EQ(b.frame.span(kAtom_vz)[1], 7);
    const auto fractional = [](const cpu::Frame& frame, int i) {
        return frame.box.to_fractional({frame.span(kAtom_x)[i], frame.span(kAtom_y)[i], frame.span(kAtom_z)[i]});
    };
    for (const auto& [before, after] : {std::pair{&first, &a.frame}, std::pair{&second, &b.frame}})
    {
        ASSERT_EQ(before->nlocal(), after->nlocal());
        for (int i = 0; i < before->nlocal(); ++i)
        {
            const auto old_position = fractional(*before, i);
            const auto new_position = fractional(*after, i);
            for (int d = 0; d < 3; ++d)
                EXPECT_NEAR(old_position[d], new_position[d], 1e-12);
        }
    }
}

TEST(GibbsVolumeMove, LaunchRejectsEitherNonpositiveVolumeWithoutRedrawing)
{
    for (const auto& [seed, expected] : {std::pair{1, -1499.641266124666}, std::pair{2, 1653.1620912906005}})
    {
        MoverHarness a{2};
        MoverHarness b{3};
        a.frame.box = cpu::Box::cubic(8);
        const auto first = a.frame.box.revision();
        const auto second = b.frame.box.revision();
        a.rng.seed(seed);
        auto reference = a.rng;
        static_cast<void>(random::UniformReal{}(reference));
        std::optional<double> delta;
        // Same uniform rule as above with half-width 2048.
        GibbsVolumeMove move(b.frame, delta, 2048);
        move.launch(a.launch());
        ASSERT_TRUE(delta);
        EXPECT_NEAR(*delta, expected, 1e-12);
        EXPECT_EQ(a.rng, reference);
        EXPECT_EQ(a.txn.verb(), Verb::None);
        EXPECT_FALSE(a.txn.log_proposal_ratio());
        EXPECT_EQ(a.frame.box.revision(), first);
        EXPECT_EQ(b.frame.box.revision(), second);
    }
}

TEST(GibbsVolumeMove, LaunchIncludesTheVolumeOfAnEmptyBox)
{
    MoverHarness a{0};
    MoverHarness b{1};
    a.frame.box = cpu::Box::cubic(8);
    a.rng.seed(1);
    a.txn.reserve_rows(a.frame, 0);
    std::optional<double> delta;
    GibbsVolumeMove move(b.frame, delta, 400);
    move.launch(a.launch());
    // Only the second box contributes a factor of V'/V.
    ASSERT_EQ(a.txn.verb(), Verb::Box);
    EXPECT_NEAR(a.frame.box.volume(), 219.1013152100262, 1e-12);
    EXPECT_NEAR(b.frame.box.volume(), 1292.8986847899737, 1e-12);
    EXPECT_NEAR(a.txn.require_log_proposal_ratio(), std::log(1.2928986847899737), 1e-12);
}
} // namespace
