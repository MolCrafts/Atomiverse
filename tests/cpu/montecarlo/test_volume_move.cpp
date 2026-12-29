/// @file tests/cpu/montecarlo/test_volume_move.cpp
/// @brief Unit tests of `cpu::mc::VolumeMove` (cpu/montecarlo/volume_move.h):
///        constructor guard and `launch()` — isotropic rescale of the box and
///        every coordinate with a full patch, the empty proposal of a clamped
///        draw, and the bootstrap no-op.

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/montecarlo/transaction.h"
#include "atomiverse/cpu/montecarlo/volume_move.h"

#include "cpu/montecarlo/mc_test_helpers.h"

using namespace ATV;
using Verb = cpu::mc::Transaction::Verb;
using atv_test::montecarlo::MoverHarness;

TEST(VolumeMove, ConstructorRejectsNonPositiveDvMax)
{
    EXPECT_THROW((cpu::mc::VolumeMove{0.0}), std::invalid_argument);
    EXPECT_THROW((cpu::mc::VolumeMove{-1.0}), std::invalid_argument);
}

TEST(VolumeMove, LaunchRescalesBoxAndEveryCoordinateIsotropically)
{
    MoverHarness h{3};
    const cpu::Frame before = h.frame;
    cpu::mc::VolumeMove mv{100.0};
    mv.launch(h.launch());

    ASSERT_EQ(h.txn.verb(), Verb::Box);
    ASSERT_EQ(h.txn.size(), 3u);                                   // every row snapshotted
    const double s = h.frame.box.length(0) / before.box.length(0); // isotropic factor
    EXPECT_NEAR(h.frame.box.length(1), before.box.length(1) * s, 1e-12);
    EXPECT_NEAR(h.frame.box.length(2), before.box.length(2) * s, 1e-12);
    for (int i = 0; i < 3; ++i)
    {
        EXPECT_EQ(h.frame.span(ATV::kAtom_x)[i], static_cast<StorageReal>(before.span(ATV::kAtom_x)[i] * s));
        EXPECT_EQ(h.frame.span(ATV::kAtom_y)[i], static_cast<StorageReal>(before.span(ATV::kAtom_y)[i] * s));
        EXPECT_EQ(h.frame.span(ATV::kAtom_z)[i], static_cast<StorageReal>(before.span(ATV::kAtom_z)[i] * s));
    }
    // ΔV bounded by δV.
    const double v0 = before.box.volume();
    EXPECT_LE(std::abs(h.frame.box.volume() - v0), 100.0 + 1e-9);

    // And a rejection restores everything bitwise.
    h.txn.rollback(h.frame);
    EXPECT_EQ(h.frame.span(ATV::kAtom_x)[1], before.span(ATV::kAtom_x)[1]);
    EXPECT_EQ(h.frame.box.cell()(2, 2), before.box.cell()(2, 2));
}

TEST(VolumeMove, LaunchProposesNothingWhenDrawClampsVolume)
{
    MoverHarness h{2};
    h.frame.box.set_cell(Mat3::diagonal(1.0, 1.0, 1.0)); // V = 1 Å³
    cpu::mc::VolumeMove mv{1e6};                         // most draws land below V' <= 0
    int none_seen = 0;
    for (int k = 0; k < 50; ++k)
    {
        mv.launch(h.launch());
        if (h.txn.verb() == Verb::None)
        {
            ++none_seen;
        }
        else
        {
            h.txn.rollback(h.frame); // keep V at 1 Å³ for the next draw
        }
    }
    EXPECT_GT(none_seen, 0); // ~50% of draws are negative-volume clamps
}

TEST(VolumeMove, LaunchSkipsBootstrapPass)
{
    MoverHarness h{2};
    const cpu::Frame before = h.frame;
    cpu::mc::VolumeMove mv{10.0};
    mv.launch(h.launch(/*step=*/-1));
    EXPECT_EQ(h.txn.size(), 0u);
    EXPECT_EQ(h.frame.box.cell()(0, 0), before.box.cell()(0, 0));
}
