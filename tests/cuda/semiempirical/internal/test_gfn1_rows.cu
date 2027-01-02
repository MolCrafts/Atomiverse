/// @file tests/cuda/semiempirical/internal/test_gfn1_rows.cu
#include "../../../../src/cuda/semiempirical/gfn1_rows.cuh"
#include <algorithm>
#include <gtest/gtest.h>

namespace
{
TEST(Gfn1Rows, MolecularRowsRejectMissingPartnersAndShortCutoffs)
{
    using namespace ATV::cuda;
    // One cluster in spatial order H, O, H. Rows ignore the classical mask.
    struct Data
    {
        int row[2] = {0, 1}, column = 0, original[kNeighborClusterSize];
        semiempirical::internal::Gfn1Geometry::Vector xyz[3] = {{{0., 0., 0.}}, {{1.8, 0., 0.}}, {{-0.5, 1.7, 0.}}};
        int error = 0, partners[9];
    } host{}, *d = nullptr;
    ASSERT_EQ(cudaMalloc(&d, sizeof(Data)), cudaSuccess);
    PairList list;
    list.cl_row_ptr = d->row;
    list.cl_col_idx = &d->column;
    list.cl_orig_index = d->original;
    list.num_clusters = 1;
    const auto check = [&](int second, double cutoff, int error) {
        std::fill_n(host.original, kNeighborClusterSize, -1);
        host.original[0] = 2;
        host.original[1] = second;
        host.original[2] = 1;
        host.error = 0;
        ASSERT_EQ(cudaMemcpy(d, &host, sizeof(Data), cudaMemcpyHostToDevice), cudaSuccess);
        semiempirical::internal::molecular_rows(list, 3, d->xyz, cutoff, d->partners, &d->error, nullptr);
        ASSERT_EQ(cudaMemcpy(&host, d, sizeof(Data), cudaMemcpyDeviceToHost), cudaSuccess);
        EXPECT_EQ(host.error, error);
        // Later stages are queued already, so the rows stay complete.
        for (int i = 0; i < 9; ++i)
            EXPECT_EQ(host.partners[i], i % 3);
    };
    check(0, 4., 0);
    check(0, 2., -6);
    check(1, 4., -6);
    ASSERT_EQ(cudaFree(d), cudaSuccess);
}
} // namespace
