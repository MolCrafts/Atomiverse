/// @file tests/cuda/communication/test_spatial_grid.cu
/// @brief cuda::SpatialGrid — 3D factorization, slab bounds, periodic
///        face neighbors, position->owner. Pure host logic (no GPU used).

#include <gtest/gtest.h>
#include <set>

#include "atomiverse/cuda/communication/spatial_grid.cuh"

using namespace ATV;
using DD = cuda::SpatialGrid;

TEST(SpatialGrid, ConstructorWithOneGpuMakesTrivialGrid)
{
    DD dd(1, 10.0, 10.0, 10.0);
    EXPECT_EQ(dd.count(), 1);
    EXPECT_EQ(dd.dims(), (std::array<int, 3>{1, 1, 1}));
    EXPECT_EQ(dd.owner_of(3, 7, 1), 0);
    for (int f = 0; f < 6; ++f)
        EXPECT_EQ(dd.face_neighbor(0, f), 0); // own periodic neighbor
}

TEST(SpatialGrid, ConstructorFactorizesGpuCountIntoBalancedDims)
{
    EXPECT_EQ(DD(2, 10, 10, 10).dims(), (std::array<int, 3>{2, 1, 1}));
    EXPECT_EQ(DD(4, 10, 10, 10).dims(), (std::array<int, 3>{2, 2, 1}));
    EXPECT_EQ(DD(8, 10, 10, 10).dims(), (std::array<int, 3>{2, 2, 2}));
    // Cubic box, n=2 splits the (tied) shortest surface — any single axis is
    // valid; just assert the product is correct.
    auto d3 = DD(3, 10, 10, 10).dims();
    EXPECT_EQ(d3[0] * d3[1] * d3[2], 3);
}

TEST(SpatialGrid, ConstructorSplitsAlongLongestAxis)
{
    // A long-x box: n=2 should split along x (smallest resulting surface).
    auto d = DD(2, 40.0, 10.0, 10.0).dims();
    EXPECT_EQ(d, (std::array<int, 3>{2, 1, 1}));
}

TEST(SpatialGrid, SubloSubhiTileTheBox)
{
    DD dd(8, 12.0, 12.0, 12.0); // 2x2x2, each slab 6x6x6
    double vol = 0.0;
    std::set<int> seen;
    for (int s = 0; s < dd.count(); ++s)
    {
        auto lo = dd.sublo(s);
        auto hi = dd.subhi(s);
        vol += (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]);
        seen.insert(s);
        for (int d = 0; d < 3; ++d)
        {
            EXPECT_GE(lo[d], 0.0);
            EXPECT_LE(hi[d], 12.0 + 1e-9);
            EXPECT_GT(hi[d], lo[d]);
        }
    }
    EXPECT_EQ(seen.size(), 8u);
    EXPECT_NEAR(vol, 12.0 * 12.0 * 12.0, 1e-6); // slabs exactly tile the box
}

TEST(SpatialGrid, OwnerOfReturnsSlabContainingPoint)
{
    DD dd(8, 12.0, 12.0, 12.0);
    // Every atom's owner slab must actually contain it.
    for (int ix = 0; ix < 6; ++ix)
    {
        const double x = 0.5 + 2.0 * ix;
        for (int iy = 0; iy < 6; ++iy)
        {
            const double y = 0.5 + 2.0 * iy;
            for (int iz = 0; iz < 6; ++iz)
            {
                const double z = 0.5 + 2.0 * iz;
                int s = dd.owner_of(x, y, z);
                auto lo = dd.sublo(s);
                auto hi = dd.subhi(s);
                EXPECT_GE(x, lo[0]);
                EXPECT_LT(x, hi[0]);
                EXPECT_GE(y, lo[1]);
                EXPECT_LT(y, hi[1]);
                EXPECT_GE(z, lo[2]);
                EXPECT_LT(z, hi[2]);
            }
        }
    }
}

TEST(SpatialGrid, OwnerOfWrapsPeriodicImages)
{
    DD dd(2, 10.0, 10.0, 10.0);                                 // 2x1x1
    EXPECT_EQ(dd.owner_of(-1.0, 5, 5), dd.owner_of(9.0, 5, 5)); // -1 wraps to 9
    EXPECT_EQ(dd.owner_of(11.0, 5, 5), dd.owner_of(1.0, 5, 5)); // 11 wraps to 1
}

TEST(SpatialGrid, FaceNeighborIsPeriodicInvolution)
{
    DD dd(8, 12.0, 12.0, 12.0); // 2x2x2: dims==2 each axis
    for (int s = 0; s < dd.count(); ++s)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            int plus = dd.face_neighbor(s, 2 * axis + 1);
            int minus = dd.face_neighbor(s, 2 * axis);
            // dims==2 → +neighbor and -neighbor are the same other slot, and
            // applying twice returns to self.
            EXPECT_EQ(plus, minus);
            EXPECT_EQ(dd.face_neighbor(plus, 2 * axis), s);
            EXPECT_NE(plus, s);
        }
    }
}
