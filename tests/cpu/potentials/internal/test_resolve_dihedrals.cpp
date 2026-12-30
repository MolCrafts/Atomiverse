#include "../../../../src/cpu/potentials/internal/resolve_dihedrals.h"
#include <gtest/gtest.h>

using namespace ATV;

TEST(ResolveDihedrals, InvalidWidthForgetsIdentityWithoutReleasingTupleStorage)
{
    cpu::Frame frame(4);
    frame.rebuild_tag_index(0, 4);
    frame.add_dihedral(0, 1, 2, 3, 0);
    cpu::Context ctx;
    const cpu::LaunchContext launch{ctx, frame, 0, 0};
    cpu::md::BondedTupleCache cache;
    cache.flat.reserve(5);
    const auto capacity = cache.flat.capacity();
    cpu::internal::resolve_dihedrals(launch, cache, 1, "DihedralQuadratic");
    ASSERT_FALSE(cache.stale(launch));

    cpu::Frame other = frame;
    other.meta.set(kDihedralPerAtom, other.meta.get(kDihedralPerAtom) + 1);
    const cpu::LaunchContext invalid{ctx, other, 0, 0};
    EXPECT_THROW(cpu::internal::resolve_dihedrals(invalid, cache, 1, "DihedralQuadratic"), std::runtime_error);
    EXPECT_TRUE(cache.stale(launch));
    EXPECT_EQ(cache.flat.capacity(), capacity);
}
