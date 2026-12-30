#include "atomiverse/cpu/path/internal/replica_snapshot.h"

#include <gtest/gtest.h>

using namespace ATV;

TEST(ReplicaSnapshot, ReplicaSnapshotDropsGhostRowsAndRestoresOnlyTheCopy)
{
    cpu::Frame initial(2);
    cpu::IdentityReplication ladder({1., 4.});
    cpu::ReplicaSet band(initial, ladder);
    auto& live = band.frame(1);
    live.grow(3);
    live.set_nghost(1);
    live.span(kAtom_tag)[0] = 11;
    live.span(kAtom_tag)[1] = 73;
    live.span(kAtom_tag)[2] = 99;
    live.span(kAtom_fx)[1] = 7;
    live.clear_tag_index();
    live.rebuild_tag_index(0, 3);
    for (const std::vector<TagInt>& tags : {std::vector<TagInt>{11, 73}, std::vector<TagInt>{73, 11}})
    {
        auto copy = cpu::path::internal::replica_snapshot(&band, 1, tags);
        EXPECT_EQ(copy.nghost(), 0);
        const auto& index = copy.meta.get(cpu::kTagIndex);
        EXPECT_EQ(index.size(), 2U);
        EXPECT_EQ(index.at(tags[0]), 0);
        EXPECT_EQ(index.at(tags[1]), 1);
        EXPECT_EQ(copy.span(kAtom_fx)[index.at(73)], 7);
        copy.span(kAtom_fx)[1] = 0;
        EXPECT_EQ(live.span(kAtom_fx)[1], 7);
        EXPECT_EQ(live.nghost(), 1);
        EXPECT_EQ(live.span(kAtom_tag)[0], 11);
    }
    EXPECT_THROW(cpu::path::internal::replica_snapshot(&band, 1, {11}), std::runtime_error);
    EXPECT_THROW(cpu::path::internal::replica_snapshot(&band, 1, {11, 42}), std::runtime_error);
}
