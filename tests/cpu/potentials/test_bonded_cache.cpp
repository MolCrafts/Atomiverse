/// @file tests/cpu/potentials/test_bonded_cache.cpp
/// @brief Unit tests of `md::BondedTupleCache` (cpu/potentials/bonded_cache.h):
///        the cache is stale exactly when the Frame's row identity changes.
#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/potentials/bonded_cache.h"

using namespace ATV;

TEST(BondedTupleCache, StaleIsTrueExactlyWhenRowsChange)
{
    cpu::Frame f(3);
    cpu::Context ctx;
    const cpu::LaunchContext lc{ctx, f, 0, 0};
    cpu::md::BondedTupleCache cache;
    EXPECT_TRUE(cache.stale(lc));
    cache.mark_built(lc);
    EXPECT_FALSE(cache.stale(lc));
    f.span(kAtom_y)[2] = 4.0; // positions move every step
    EXPECT_FALSE(cache.stale(lc));
    f.copy_row(0, 1); // sort / exchange compaction
    EXPECT_TRUE(cache.stale(lc));
    cache.mark_built(lc);
    f.set_nghost(0); // borders rebuild
    EXPECT_TRUE(cache.stale(lc));
}

TEST(BondedTupleCache, InvalidateForgetsIdentityWithoutReleasingTupleStorage)
{
    cpu::Frame frame(4);
    cpu::Context ctx;
    const cpu::LaunchContext launch{ctx, frame, 0, 0};
    cpu::md::BondedTupleCache cache;
    cache.flat.reserve(5);
    cache.mark_built(launch);
    const auto capacity = cache.flat.capacity();
    cache.invalidate();
    EXPECT_TRUE(cache.stale(launch));
    EXPECT_EQ(cache.flat.capacity(), capacity);
}
