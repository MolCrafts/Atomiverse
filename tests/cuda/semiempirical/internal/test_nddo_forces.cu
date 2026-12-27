/// @file tests/cuda/semiempirical/internal/test_nddo_forces.cu
/// @brief CUDA analytic NDDO pair forces `pair_forces`
///        (cuda/semiempirical/internal/nddo_forces.cuh) at a fixed density;
///        never an SCF solve.
#include "cuda/semiempirical/internal/nddo_two_center_helpers.h"

#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
namespace gpu = ATV::cuda::semiempirical::internal;
namespace cpu = ATV::cpu::semiempirical;

class NddoForces : public atv_test::semiempirical::NddoTwoCenterFixture {
  protected:
    // Canonical CPU analytic pair derivatives contracted at the same fixed P;
    // no SCF and no displaced-coordinate production reference.
    std::array<double, 3 * na> reference_forces(double alpha) const {
        std::array<double, 3 * na> force{};
        for (int i = 1; i < na; ++i)
            for (int j = 0; j < i; ++j) {
                cpu::NDDOSystem pair;
                pair.atoms = {system.atoms[j], system.atoms[i]};
                const int nj = pair.atoms[0].n_orbitals;
                const int ni = pair.atoms[1].n_orbitals;
                pair.n_orbitals = ni + nj;
                pair.atoms[0].first_ao = 0;
                pair.atoms[0].last_ao = nj - 1;
                pair.atoms[1].first_ao = nj;
                pair.atoms[1].last_ao = nj + ni - 1;
                const std::array<ATV::StorageReal, 2> xx{hx[j], hx[i]},
                    yy{hy[j], hy[i]}, zz{hz[j], hz[i]};
                const std::array<double, 3> xi{hx[i], hy[i], hz[i]},
                    xj{hx[j], hy[j], hz[j]};
                const auto dh =
                    cpu::internal::hcore_pair_derivative(pair, xi, xj);
                const auto dw = cpu::internal::two_center_integral_derivative(
                    pair, xx.data(), yy.data(), zz.data(), 1, 0);
                const auto element = [&](int a, int b) {
                    const int ga = a < nj ? system.atoms[j].first_ao + a
                                          : system.atoms[i].first_ao + a - nj;
                    const int gb = b < nj ? system.atoms[j].first_ao + b
                                          : system.atoms[i].first_ao + b - nj;
                    return density[gb * n + ga];
                };
                for (int d = 0; d < 3; ++d) {
                    double g = dh[d].nuclear_repulsion_ev;
                    for (int a = 0; a < ni + nj; ++a)
                        for (int b = 0; b <= a; ++b)
                            g += (a == b ? 1.0 : 2.0) * element(a, b)
                                 * dh[d].packed_hcore[cpu::packed_index(a, b)];
                    int ip = 0;
                    for (int a = 0; a < ni; ++a)
                        for (int b = 0; b <= a; ++b, ++ip) {
                            int jp = 0;
                            for (int c = 0; c < nj; ++c)
                                for (int e = 0; e <= c; ++e, ++jp) {
                                    const int aa = a + nj, bb = b + nj;
                                    const double exchange =
                                        0.25
                                        * (alpha * alpha
                                           + (1 - alpha) * (1 - alpha))
                                        * (element(aa, c) * element(bb, e)
                                           + element(aa, e) * element(bb, c)
                                           + element(bb, c) * element(aa, e)
                                           + element(bb, e) * element(aa, c));
                                    g += (a == b ? 1.0 : 2.0)
                                         * (c == e ? 1.0 : 2.0)
                                         * (element(aa, bb) * element(c, e)
                                            - exchange)
                                         * dw[d][ip * (nj * (nj + 1) / 2) + jp];
                                }
                        }
                    force[3 * i + d] -= g;
                    force[3 * j + d] += g;
                }
            }
        return force;
    }

    void check_forces(double alpha = 0.5) {
        const auto expected = reference_forces(alpha);
        // Reuse fixture diagnostic tile storage for 3N output; the API owns none.
        gpu::pair_forces(na, n, atoms, dx, dy, dz, dp, tiles, status, stream,
                         alpha == 0.5 ? nullptr : ds);
        std::array<double, 3 * na> actual{};
        int error = -1;
        ASSERT_EQ(cudaMemcpyAsync(actual.data(), tiles, sizeof(actual),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaMemcpyAsync(&error, status, sizeof(error),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(error, 0);
        for (int i = 0; i < 3 * na; ++i)
            EXPECT_NEAR(actual[i], expected[i], 2e-9) << "component=" << i;
        for (int d = 0; d < 3; ++d) {
            double sum = 0;
            for (int i = 0; i < na; ++i)
                sum += actual[3 * i + d];
            EXPECT_NEAR(sum, 0.0, 2e-10);
        }
    }
};

TEST_P(NddoForces, PairForcesContractUnequalSpinExchange) {
    // Adjacent fixture planes ds and dh are free for the two spin densities.
    std::vector<double> planes(2 * nn);
    for (int i = 0; i < nn; ++i) {
        planes[i] = 0.75 * density[i];
        planes[nn + i] = 0.25 * density[i];
    }
    ASSERT_EQ(cudaMemcpyAsync(ds, planes.data(), planes.size() * sizeof(double),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    check_forces(0.75);
}

TEST_P(NddoForces, PairForcesMatchCpuAcrossCHNOAxesAndDistances) {
    const auto x0 = x, y0 = y, z0 = z;
    for (double scale : {0.5, 1.0, 2.0, 8.0}) {
        for (int i = 0; i < na; ++i) {
            x[i] = x0[i] * scale + 0.25;
            y[i] = y0[i] * scale - 0.375;
            z[i] = z0[i] * scale + 0.125;
        }
        upload_geometry();
        check_forces();
    }
    // Both sides of the transverse-axis gauge switch, plus its exact value.
    for (double uz : {0.8 - 1e-7, 0.8, 0.8 + 1e-7}) {
        x = x0;
        y = y0;
        z = z0;
        x[3] = x[1] + 1.3 * std::sqrt(1.0 - uz * uz);
        y[3] = y[1];
        z[3] = z[1] + 1.3 * uz;
        upload_geometry();
        check_forces();
    }
}

TEST_P(NddoForces, PairForcesMatchCpuForIsolatedCoreAndDensityTerms) {
    const auto saved = density;
    for (int mode = 0; mode < 3; ++mode) {
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                density[j * n + i] =
                    mode == 0
                        ? 0.0
                        : (mode == 1 && i != j ? 0.0
                                               : -0.37 * saved[j * n + i]);
        ASSERT_EQ(cudaMemcpyAsync(dp, density.data(), nn * sizeof(double),
                                  cudaMemcpyHostToDevice, stream),
                  cudaSuccess);
        check_forces();
    }
}

TEST_P(NddoForces, PairForcesReportInvalidInputAndRetryWithoutStaleOutput) {
    const auto x0 = x, y0 = y, z0 = z;
    const auto expect_error = [&](int wanted) {
        gpu::pair_forces(na, n, atoms, dx, dy, dz, dp, tiles, status, stream);
        int error = 0;
        EXPECT_EQ(cudaMemcpyAsync(&error, status, sizeof(error),
                                  cudaMemcpyDeviceToHost, stream),
                  cudaSuccess);
        EXPECT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        EXPECT_EQ(error, wanted);
    };
    x[1] = x[0];
    y[1] = y[0];
    z[1] = z[0];
    upload_geometry();
    expect_error(1);
    x = x0;
    y = y0;
    z = z0;
    upload_geometry();
    check_forces();
    x[0] = std::numeric_limits<double>::quiet_NaN();
    upload_geometry();
    expect_error(1);
    x = x0;
    y = y0;
    z = z0;
    upload_geometry();
    check_forces();
    const double saved = density[0];
    density[0] = std::numeric_limits<double>::infinity();
    ASSERT_EQ(cudaMemcpyAsync(dp, density.data(), nn * sizeof(double),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    expect_error(1);
    density[0] = saved;
    ASSERT_EQ(cudaMemcpyAsync(dp, density.data(), nn * sizeof(double),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    check_forces();
    const int saved_z = descriptors[0].atomic_number;
    descriptors[0].atomic_number = 9;
    ASSERT_EQ(cudaMemcpyAsync(atoms, descriptors.data(), sizeof(descriptors),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    expect_error(2);
    descriptors[0].atomic_number = saved_z;
    ASSERT_EQ(cudaMemcpyAsync(atoms, descriptors.data(), sizeof(descriptors),
                              cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    check_forces();
    EXPECT_THROW(
        gpu::pair_forces(na, n, atoms, dx, dy, dz, dp, dp, status, stream),
        std::invalid_argument);
}

INSTANTIATE_TEST_SUITE_P(AM1AndRM1, NddoForces, ::testing::Bool());
} // namespace
