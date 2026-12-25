#include "atomiverse/cpu/scf/internal/krhf_fermi.h"
#include "atomiverse/cuda/scf/internal/krhf_fermi.cuh"
#include <gtest/gtest.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>

TEST(KrhfBands, FillMatchesCpuAcrossUnequalRanksAndExcludesPadding) {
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
        KrhfBands bands{nk,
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
