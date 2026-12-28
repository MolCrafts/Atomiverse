#include "../special_bonds_helpers.h"
#include "atomiverse/cpu/potentials/internal/special_pair_rows.h"

namespace {
using namespace ATV;

TEST(SpecialPairRows, RowsReuseStorageAcrossListGrowthAndTagChanges) {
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
TEST(SpecialPairRows, RowsExcludeOnlyLeadingZeroWeightTiers) {
    auto frame = atv_test::potentials::four_atom_chain();
    auto pairs = atv_test::potentials::only_14();
    pairs.neighbors = {3, 2, 1};
    pairs.total_pairs = pairs.numneigh[0] = 3;
    cpu::internal::SpecialPairRows cache;
    for (int tiers = 1; tiers <= 3; ++tiers) {
        cache.build(frame, 0, tiers < 2, tiers < 3);
        const auto view = cache.rows(frame, pairs);
        EXPECT_EQ(view.scales, nullptr);
        ASSERT_EQ(view.rows.numneigh[0], 3 - tiers);
        for (int k = 0; k < 3 - tiers; ++k)
            EXPECT_EQ(view.rows.neighbors[k], 3 - k);
    }
}
} // namespace
