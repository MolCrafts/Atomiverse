/// @file tests/cuda/scf/internal/test_rhf_scf_cycle.cu
/// @brief `cuda::scf::internal::RhfScfCycle`: one workspace for every
///        geometry of the same nuclei.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/scf/internal/rhf_scf_cycle.cuh"

namespace {
using namespace ATV::cuda::scf;

/// Two one-electron atoms with one s and one p shell each.
class RhfScfCycle : public ::testing::Test {
  protected:
    ATV::cuda::Frame frame;
    internal::EriPairOrder order;
    const std::vector<double> alpha{1.3, 0.4, 0.9, 0.3, 1.1, 0.5, 0.8, 0.2};
    const std::vector<double> coeff{0.6, 0.5, 0.7, 0.4, 0.5, 0.6, 0.4, 0.8};
    const int L[4] = {0, 1, 0, 1}, atom[4] = {0, 0, 1, 1};

    void SetUp() override {
        const int z[] = {1, 1};
        frame.n_atoms_ = 2;
        ATV_CUDA_CHECK(cudaMalloc(&frame.atoms.atomic_number, sizeof(z)));
        ATV_CUDA_CHECK(cudaMemcpy(frame.atoms.atomic_number, z, sizeof(z),
                                  cudaMemcpyHostToDevice));
        order.reserve(nullptr);
    }
    void TearDown() override { cudaFree(frame.atoms.atomic_number); }

    std::unique_ptr<internal::RhfScfCycle> make(bool ragged) {
        const int nprim[] = {2, 2, 2, 2}, offset[] = {0, 2, 4, 6};
        auto fock = ragged
                        ? std::make_unique<internal::RHFFockDevice>(
                              4, 8, alpha.data(), coeff.data(), 8, nprim,
                              offset, L, atom, 1)
                        : std::make_unique<internal::RHFFockDevice>(
                              4, 8, 2, alpha.data(), coeff.data(), L, atom, 1);
        auto cycle = std::make_unique<internal::RhfScfCycle>(std::move(fock), 1,
                                                             1e-9, 0);
        cycle->build(nullptr, frame);
        return cycle;
    }

    /// S, Hcore, X and the ERIs of the current geometry.
    static std::vector<double> integrals(const SCFWorkspace& ws) {
        const std::size_t nn = ws.n * ws.n;
        std::vector<double> values(3 * nn + nn * nn);
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
        std::size_t at = 0;
        for (const auto& [from, size] :
             {std::pair<const double*, std::size_t>{ws.S, nn},
              {ws.Hcore, nn},
              {ws.X, nn},
              {ws.ERI, nn * nn}}) {
            ATV_CUDA_CHECK(cudaMemcpy(values.data() + at, from,
                                      size * sizeof(double),
                                      cudaMemcpyDeviceToHost));
            at += size;
        }
        return values;
    }
};

TEST_F(RhfScfCycle, RefreshMatchesAFreshBuildAtTheNewGeometry) {
    const double first[] = {0, 0, 0, 1.4, 0.2, -0.3};
    const double second[] = {0.1, -0.2, 0.3, 1.9, 0.5, 0.4};
    for (bool ragged : {false, true}) {
        SCOPED_TRACE(ragged ? "ragged shells" : "uniform s/p shells");
        auto moved = make(ragged), fresh = make(ragged);
        moved->refresh(nullptr, frame, {}, order, first);
        const auto old = integrals(moved->workspace());
        moved->refresh(nullptr, frame, {}, order, second);
        fresh->refresh(nullptr, frame, {}, order, second);
        const auto got = integrals(moved->workspace());
        const auto want = integrals(fresh->workspace());
        double change = 0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            EXPECT_NEAR(got[i], want[i], 1e-13) << "entry " << i;
            change = std::max(change, std::abs(got[i] - old[i]));
        }
        EXPECT_GT(change, 1e-2);
        moved->destroy();
        fresh->destroy();
    }
}
} // namespace

#endif // ATV_HAS_HF
