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

TEST(BondedTupleCache, CoefficientPreservesPartitionAcrossRebuilds)
{
    struct Term
    {
        cpu::md::BondedTupleCache cache_;
    } term;
    auto& cache = term.cache_;
    EXPECT_EQ(cache.coefficient(3), 3);
    using Types = cpu::internal::BondedTypes;
    using Entries = std::vector<std::array<int, 3>>;
    Types::assign(std::make_shared<Types>(Entries{{2000000000, 1, 3}, {7, 0, 7}}), term, 1);
    cpu::Frame f(1);
    cpu::Context ctx;
    const cpu::LaunchContext lc{ctx, f, 0, 0};
    cache.mark_built(lc);
    cache.invalidate();
    EXPECT_TRUE(cache.stale(lc));
    EXPECT_EQ(cache.coefficient(2000000000), 3);
    cache.clear();
    EXPECT_FALSE(cache.coefficient(7).has_value());
    EXPECT_EQ(cache.coefficient(2000000000), 3);
    EXPECT_LT(cache.coefficient(0).value(), 0);
    EXPECT_LT(cache.coefficient(-1).value(), 0);
}

TEST(BondedTypes, ConstructorRejectsAmbiguousAndNegativeKeys)
{
    using Types = cpu::internal::BondedTypes;
    EXPECT_THROW(Types({{1, 0, 0}, {1, 1, 0}}), std::invalid_argument);
    EXPECT_THROW(Types({{1, 0, -1}}), std::invalid_argument);
    const Types compact({{1, 0, 0}, {0, 1, 1}});
    EXPECT_EQ(compact.coefficient(1, 0), 0);
    EXPECT_FALSE(compact.coefficient(0, 0).has_value());
}
