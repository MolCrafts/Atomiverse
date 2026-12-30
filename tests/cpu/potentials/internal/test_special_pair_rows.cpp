#include "../special_bonds_helpers.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace
{
using namespace ATV;

TEST(SpecialPairRows, RowsReuseStorageAcrossListGrowthAndTagChanges)
{
    auto frame = atv_test::potentials::four_atom_chain();
    auto pairs = atv_test::potentials::only_14();
    cpu::internal::SpecialPairRows cache;
    cache.build(frame, 1, 0, 0.5);
    const auto first = cache.rows(frame, pairs);
    ASSERT_NE(first.scales, nullptr);
    EXPECT_EQ(first.scales[0], 0.5);

    pairs.neighbors = {1, 2, 3};
    pairs.total_pairs = pairs.numneigh[0] = 3;
    ++pairs.version;
    const auto grown = cache.rows(frame, pairs);
    ASSERT_EQ(first.rows.neighbors, grown.rows.neighbors);
    ASSERT_EQ(first.scales, grown.scales);
    ASSERT_EQ(grown.rows.numneigh[0], 2);
    EXPECT_EQ(grown.scales[0], 1);
    EXPECT_EQ(grown.scales[1], 0.5);

    std::swap(frame.span(kAtom_tag)[2], frame.span(kAtom_tag)[3]);
    ++pairs.version;
    const auto moved = cache.rows(frame, pairs);
    ASSERT_EQ(moved.rows.numneigh[0], 2);
    EXPECT_EQ(moved.rows.neighbors[1], 2);
    EXPECT_EQ(moved.scales[1], 0.5);
}

TEST(SpecialPairRows, RowsKeepOriginalOffsetsWithoutExclusions)
{
    auto frame = atv_test::potentials::four_atom_chain();
    auto pairs = atv_test::potentials::only_14();
    pairs.neighbors = {2, 3, 1};
    pairs.firstneigh[0] = 1;
    pairs.numneigh[0] = 2;
    pairs.total_pairs = 3;
    cpu::internal::SpecialPairRows cache;
    cache.build(frame, 1, 0.75, 0.5);
    const auto view = cache.rows(frame, pairs);
    EXPECT_EQ(view.rows.neighbors, pairs.neighbors.data());
    EXPECT_EQ(view.rows.firstneigh, pairs.firstneigh.data());
    ASSERT_NE(view.scales, nullptr);
    EXPECT_EQ(view.scales[1], 0.5);
    EXPECT_EQ(view.scales[2], 1);

    pairs.neighbors[1] = 1;
    pairs.neighbors[2] = 2;
    ++pairs.version;
    const auto moved = cache.rows(frame, pairs);
    ASSERT_NE(moved.scales, nullptr);
    EXPECT_EQ(moved.scales[1], 1);
    EXPECT_EQ(moved.scales[2], 0.75);
}

TEST(SpecialPairRows, RowsResolveTagCollisionsBeforeExcludingNeighbors)
{
    auto frame = atv_test::potentials::four_atom_chain();
    frame.span(kAtom_tag)[3] = 1025;
    auto pairs = atv_test::potentials::only_14();
    pairs.neighbors = {1, 3, 2};
    pairs.total_pairs = pairs.numneigh[0] = 3;
    cpu::internal::SpecialPairRows cache;
    cache.build(frame, 0, 0, 1);
    const auto view = cache.rows(frame, pairs);
    ASSERT_EQ(view.rows.numneigh[0], 1);
    EXPECT_EQ(view.rows.neighbors[0], 3);
}
} // namespace
