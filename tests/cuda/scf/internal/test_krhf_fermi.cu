#include "atomiverse/cpu/scf/internal/krhf_fermi.h"
#include "atomiverse/cuda/scf/internal/krhf_fermi.cuh"
#include <gtest/gtest.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

namespace {
class KrhfBands : public testing::Test {
  protected:
    thrust::device_vector<int> valid{std::vector<int>{0, 1}};
    thrust::device_vector<int> info = thrust::device_vector<int>(1, 0);
    thrust::device_vector<double> eps{std::vector<double>{-1, 1}};
    thrust::device_vector<double> occ = thrust::device_vector<double>(2);
    thrust::device_vector<double> saved = thrust::device_vector<double>(2);
    thrust::device_vector<double> partial = thrust::device_vector<double>(2);
    thrust::device_vector<ATV::cuda::scf::internal::KrhfState> state =
        thrust::device_vector<ATV::cuda::scf::internal::KrhfState>(
            1, ATV::cuda::scf::internal::KrhfState{});
    ATV::cuda::scf::internal::KrhfBands bands{1,
                                              2,
                                              2,
                                              0.2,
                                              valid.data().get(),
                                              eps.data().get(),
                                              occ.data().get(),
                                              saved.data().get(),
                                              partial.data().get(),
                                              state.data().get()};
};
} // namespace

TEST_F(KrhfBands, FillMatchesCpuAcrossUnequalRanksAndExcludesPadding) {
    using namespace ATV::cuda::scf::internal;
    using thrust::raw_pointer_cast;
    for (int nk : {2, 1026}) {
        std::vector<std::vector<double>> eps(nk, {-0.5, 0.25});
        eps[0].resize(1);
        std::vector<int> valid;
        std::vector<double> padded(2 * nk, -1e8);
        for (int k = 0; k < nk; k++)
            for (int i = 0; i < static_cast<int>(eps[k].size()); i++) {
                valid.push_back(2 * k + i);
                padded[2 * k + i] = eps[k][i];
            }
        std::vector<double> spectrum;
        ATV::cpu::scf::internal::KrhfFilling cpu;
        ATV::cpu::scf::internal::krhf_fermi(eps, nk, 0.2, spectrum, cpu);
        thrust::device_vector<int> indices(valid), info(nk, 0);
        thrust::device_vector<double> energies(padded), occ(2 * nk, 0.),
            partial(nk);
        thrust::device_vector<KrhfState> state(1, KrhfState{});
        ATV::cuda::scf::internal::KrhfBands bands{
            nk,
            static_cast<int>(valid.size()),
            nk,
            0.2,
            raw_pointer_cast(indices.data()),
            raw_pointer_cast(energies.data()),
            raw_pointer_cast(occ.data()),
            nullptr,
            raw_pointer_cast(partial.data()),
            raw_pointer_cast(state.data())};
        bands.fill(raw_pointer_cast(info.data()), nullptr);
        KrhfState result = state[0];
        ASSERT_FALSE(result.failed);
        EXPECT_NEAR(result.current.mu, cpu.mu.value(), 1e-12);
        EXPECT_NEAR(result.current.entropy, cpu.entropy, 1e-12);
        EXPECT_NEAR(result.current.electrons, cpu.electrons, 1e-12);
        thrust::host_vector<double> actual = occ;
        EXPECT_EQ(actual[1], 0);
        for (int k = 0; k < nk; k++)
            for (int i = 0; i < static_cast<int>(eps[k].size()); i++)
                EXPECT_NEAR(actual[2 * k + i], cpu.occupations[k][i], 1e-12);
    }
}

TEST_F(KrhfBands, FillUsesExactFullOccupations) {
    bands.fill(info.data().get(), nullptr);
    const ATV::cuda::scf::internal::KrhfState r = state[0];
    EXPECT_FALSE(r.failed);
    EXPECT_EQ(r.current.electrons, 4);
    EXPECT_EQ(r.current.entropy, 0);
    EXPECT_EQ(double(occ[1]), 2);
}

TEST_F(KrhfBands, FillRejectsInvalidSolverStatus) {
    info[0] = 1;
    bands.fill(info.data().get(), nullptr);
    const ATV::cuda::scf::internal::KrhfState r = state[0];
    EXPECT_TRUE(r.failed);
}

TEST_F(KrhfBands, SaveFreezesEvaluatedPopulationAfterAcceptance) {
    bands.fill(info.data().get(), nullptr);
    bands.save(nullptr);
    bands.check(bands.eps, 0, 1e-12, nullptr);
    bands.check(bands.eps, 0, 1e-12, nullptr);
    occ[0] = 0;
    bands.save(nullptr);
    const ATV::cuda::scf::internal::KrhfState r = state[0];
    EXPECT_TRUE(r.accepted);
    EXPECT_EQ(r.evaluated.electrons, 4);
    EXPECT_EQ(double(saved[0]), 2);
}

TEST_F(KrhfBands, CheckUsesOnlyEnergyChangeForIntegerFilling) {
    bands.sigma = 0;
    bands.pairs = 1;
    occ[0] = 2;
    bands.save(nullptr);
    bands.check(bands.eps, 0, 1e-12, nullptr);
    occ[0] = 0;
    occ[1] = 2;
    bands.check(bands.eps, 0, 1e-12, nullptr);
    const ATV::cuda::scf::internal::KrhfState r = state[0];
    EXPECT_EQ(r.iteration, 2);
    EXPECT_EQ(r.residual, 2);
    EXPECT_TRUE(r.accepted);
}
