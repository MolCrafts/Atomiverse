#include <gtest/gtest.h>

#include "atomiverse/cpu/potentials/pair_martini3.h"
#include "cpu/neighbor/all_pairs_list.h"

using namespace ATV;

TEST(PairMartini3, ConstructorRejectsMissingCrossTerm)
{
    EXPECT_THROW((cpu::PairMartini3{{{0, 0, 1, 1}, {1, 1, 2, 1}}, 2, 1, 3}), std::invalid_argument);
}

TEST(PairMartini3, MemoryBytesCountsResolvedTableAndFilteredRows)
{
    cpu::PairMartini3 pair{{{0, 0, 1, 1}, {0, 1, 1, 1}, {1, 1, 2, 1}}, 2, 1, 3};
    constexpr auto table = 4 * sizeof(LJPairCoeff);
    EXPECT_EQ(pair.memory_bytes(), table);
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = 0;
    f.span(kAtom_type)[1] = 1;
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_charge)[0] = f.span(kAtom_charge)[1] = 0;
    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &pairs;
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0});
    // Each owner has a count and an offset. The half list keeps one neighbor.
    EXPECT_EQ(pair.memory_bytes(), table + (2 * f.capacity() + 1) * sizeof(int));
    pair.destroy({ctx, f});
    EXPECT_EQ(pair.memory_bytes(), table);
}

TEST(PairMartini3, LaunchAddsFiniteDielectricAndShiftedLennardJones)
{
    cpu::Frame f(2);
    f.box = cpu::Box::cubic(10);
    f.span(kAtom_type)[0] = f.span(kAtom_type)[1] = 0;
    f.span(kAtom_x)[1] = 1;
    f.span(kAtom_charge)[0] = 1;
    f.span(kAtom_charge)[1] = -1;
    cpu::Context ctx;
    const auto pairs = atv_test::all_pairs_half(2);
    ctx.md.pair_list = &pairs;
    cpu::PairMartini3 pair{{{0, 0, 1, 1}}, 2, 3, 4};
    pair.build({ctx, f});
    pair.launch({ctx, f, 0, 0});
    // r = sigma = 1, rc = 2, D = 4 gives krf = 1/24, crf = 2/3.
    // The LJ shift is 4 (1/64 - 1/4096), and F/r = 24 - 3 (1 - 2/24).
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyPair), 63.0 / 1024 - 9.0 / 8);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[0], -21.25);
    EXPECT_DOUBLE_EQ(f.span(kAtom_fx)[1], 21.25);
    pair.destroy({ctx, f});
}
