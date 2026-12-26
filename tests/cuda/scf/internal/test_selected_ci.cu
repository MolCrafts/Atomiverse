#include "atomiverse/cpu/scf/internal/ci_engine.h"
#include "atomiverse/cpu/scf/internal/selected_ci.h"
#include "atomiverse/cpu/scf/rhf.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/scf/internal/selected_ci.cuh"
#include <algorithm>
#include <gtest/gtest.h>
#include <thrust/copy.h>
#include <thrust/device_vector.h>

namespace {
constexpr std::uint64_t mask = 0x80201000000015ULL;
__global__ void signs(int* out) {
    int i = blockIdx.x, a = threadIdx.x;
    if ((mask >> i & 1) && !(mask >> a & 1))
        out[i * 56 + a] = ATV::cuda::scf::internal::excitation_sign(mask, i, a);
}
} // namespace

TEST(SelectedCI, ExcitationSignMatchesCpuAcrossWordBoundary) {
    int* device = nullptr;
    int host[56 * 56];
    ASSERT_EQ(ATV::cuda::device_malloc(&device, sizeof(host)), cudaSuccess);
    signs<<<56, 56>>>(device);
    auto status =
        cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost);
    EXPECT_EQ(cudaFree(device), cudaSuccess);
    ASSERT_EQ(status, cudaSuccess);
    for (int i = 0; i < 56; ++i)
        for (int a = 0; a < 56; ++a)
            if ((mask >> i & 1) && !(mask >> a & 1))
                EXPECT_EQ(host[i * 56 + a],
                          ATV::cpu::scf::jw_single_sign(mask, i, a));
}

namespace {
__global__ void select_parent(const double* g, double weight, double cutoff,
                              std::uint64_t* out) {
    // Both singles clear the screen independently of the ordered double.
    double maxima[16]{};
    maxima[2 * 4 + 1] = maxima[3 * 4 + 1] = 1.;
    ATV::cuda::scf::internal::emit_candidates(3, 4, 2, g, maxima, weight,
                                              cutoff, out);
}
} // namespace

TEST(SelectedCI, EmitCandidatesMatchesCpuAtWeightedDoubleCutoff) {
    using namespace ATV::cpu::scf;
    RHF hf{BasisSet::STO3G};
    SelectedCI method{hf};
    method.select_cutoff = 0.25;
    xt::xtensor<double, 2> h = xt::zeros<double>({4, 4});
    xt::xtensor<double, 4> g = xt::zeros<double>({4, 4, 4, 4});
    g(2, 1, 2, 0) = g(3, 1, 2, 0) = 2.;
    constexpr double weight = 0.5;
    constexpr auto unused = ~std::uint64_t{0};
    for (double integral : {0.75, 1., 1.25}) {
        SCOPED_TRACE(integral);
        g(2, 1, 3, 0) = integral;
        internal::SelectedSpace cpu(method, h, g, 2);
        cpu.coefficients[0] = weight;
        cpu.enlarge();

        thrust::device_vector<double> eri(g.data(), g.data() + g.size());
        // One parent, four possible singles and one double.
        thrust::device_vector<std::uint64_t> keys(6, unused);
        select_parent<<<1, 128>>>(thrust::raw_pointer_cast(eri.data()), weight,
                                  method.select_cutoff,
                                  thrust::raw_pointer_cast(keys.data()));
        ASSERT_EQ(cudaGetLastError(), cudaSuccess);
        std::vector<std::uint64_t> emitted(keys.size());
        thrust::copy(keys.begin(), keys.end(), emitted.begin());
        std::erase(emitted, unused);
        std::ranges::sort(emitted);
        EXPECT_EQ(emitted, cpu.alphas());
    }
}
