#include "atomiverse/cpu/gpw/bands_dos.h"
#include "atomiverse/cuda/device/compat/thrust/device_vector.h"
#include "atomiverse/cuda/gpw/internal/kpoint_bands.cuh"
#include "atomiverse/cuda/gpw/internal/kpoint_dos.cuh"

#include <gtest/gtest.h>

namespace {
TEST(KpointBands, SolveMatchesComplexCanonicalProjectionAtUnequalRanks) {
    using namespace ATV::cpu::gpw::internal;
    using namespace ATV::cuda::gpw::internal;
    using Z = std::complex<double>;
    KpointBasisGrid grid;
    grid.nb = 3;
    grid.npts = 2;
    grid.gidx = {0, 1};
    grid.weight = 0.5;
    std::vector<KOrth> orth;
    std::vector<CplxMatrix> h0;
    const std::vector<double> potential{0.2, -0.3};
    std::vector<std::vector<double>> expected;
    for (int k = 0; k < 3; ++k) {
        grid.chi.push_back({1, Z(0, k + 1), 0.4, 0.1, 0.2, Z(0, 1)});
        CplxMatrix overlap = xt::zeros<Z>({3, 3});
        overlap(0, 0) = 1;
        overlap(1, 1) = 2;
        overlap(0, 1) = Z(0, 0.25);
        overlap(1, 0) = std::conj(overlap(0, 1));
        overlap(2, 2) = k == 2 ? 1 : 1e-12;
        orth.emplace_back(overlap, 1e-10);
        CplxMatrix h = xt::zeros<Z>({3, 3});
        h(0, 1) = Z(0.3, -0.5);
        h(1, 0) = std::conj(h(0, 1));
        h(2, 2) = -1;
        h0.push_back(h);
        h += integrate_potential_k(grid, k, potential);
        expected.push_back(diagonalize_k(h, orth.back()).first);
    }
    KpointBasisDevice basis(nullptr, grid);
    KpointBands bands(basis, orth, h0);
    thrust::device_vector<double> v(potential.begin(), potential.end()),
        levels(9, NAN);
    thrust::device_vector<int> info(3, -1);
    thrust::device_vector<BandEdges> edges(1);
    bands.solve(v.data().get(), grid.weight, 3, levels.data().get(),
                info.data().get());
    band_edges(nullptr, levels.data().get(), 3, 3, 2, nullptr, 1, 0,
               edges.data().get());
    for (int k = 0; k < 3; ++k) {
        ASSERT_EQ(info[k], 0);
        for (size_t j = 0; j < expected[k].size(); ++j)
            EXPECT_NEAR(double(levels[3 * k + j]), expected[k][j],
                        std::max(1e-12, 1e-9 * std::abs(expected[k][j])));
        if (k < 2)
            EXPECT_TRUE(std::isnan(double(levels[3 * k + 2])));
    }
    const BandEdges actual = edges[0];
    double vbm, cbm;
    int vk, ck, vb, cb;
    ATV::cpu::gpw::gap_from_spectrum(expected, 1, vbm, cbm, vk, ck, vb, cb);
    EXPECT_EQ(actual.vbm_k, vk);
    EXPECT_EQ(actual.cbm_k, ck);
    EXPECT_NEAR(actual.vbm, vbm, 1e-12);
    EXPECT_NEAR(actual.cbm, cbm, 1e-12);
}
} // namespace
