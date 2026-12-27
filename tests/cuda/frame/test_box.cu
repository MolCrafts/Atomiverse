#include <gtest/gtest.h>

#include "atomiverse/cuda/frame/box.cuh"

namespace {
using namespace ATV::cuda;

__global__ void minimum_image(BoxGeometry<force_t> box, force_t* d) {
    box.min_image(d[0], d[1], d[2]);
}

TEST(BoxGeometry, MinImagePreservesCartesianComponents) {
    Box box;
    const geom_t tilted[] = {16, 2, 1, 0, 20, 3, 0, 0, 24};
    box.assign_cell(tilted);
    force_t* d;
    ASSERT_EQ(cudaMallocManaged(&d, 3 * sizeof(force_t)), cudaSuccess);
    auto check = [&](force_t x, force_t y, force_t z, force_t a, force_t b,
                     force_t c) {
        d[0] = x;
        d[1] = y;
        d[2] = z;
        minimum_image<<<1, 1>>>(box.as<force_t>(), d);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        EXPECT_EQ(d[0], a);
        EXPECT_EQ(d[1], b);
        EXPECT_EQ(d[2], c);
    };
    check(1, 0, 1, 1, 0, 1);
    check(0, 1, 1, 0, 1, 1);
    check(1, 0x1p-40, 1, 1, 0x1p-40, 1);
    for (int sign : {-1, 1}) {
        for (int j = 0; j < 3; ++j)
            check(1 + sign * tilted[j], sign * tilted[j + 3],
                  1 + sign * tilted[j + 6], 1, 0, 1);
        check(1 + sign * 15, -sign * 17, 1 + sign * 24, 1, 0, 1);
        check(sign * 8, 0, 0, sign * 8, 0, 0);
        check(sign * 24, 0, 0, -sign * 8, 0, 0);
    }
    const geom_t diagonal[] = {16, 0, 0, 0, 20, 0, 0, 0, 24};
    box.assign_cell(diagonal);
    check(17, -20, 25, 1, 0, 1);
    EXPECT_EQ(cudaFree(d), cudaSuccess);
}
} // namespace
