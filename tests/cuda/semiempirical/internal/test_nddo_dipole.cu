/// @file tests/cuda/semiempirical/internal/test_nddo_dipole.cu
/// @brief Publish fixed total densities without running the SCF.
#include "atomiverse/core/internal/scope_exit.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/semiempirical/internal/nddo_dipole.h"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include "cpu/semiempirical/internal/nddo_dipole_helpers.h"
#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace
{
namespace gpu = ATV::cuda::semiempirical::internal;
namespace cpu = ATV::cpu::semiempirical;
using namespace atv_test::semiempirical::dipole;

void check_publication(const Pin& pin, int copies)
{
    const int count = static_cast<int>(pin.sites.size()) * copies;
    ATV::cpu::Frame frame(count);
    auto x = frame.span(ATV::kAtom_x);
    auto y = frame.span(ATV::kAtom_y);
    auto z = frame.span(ATV::kAtom_z);
    for (int i = 0; i < count; ++i)
    {
        const auto& site = pin.sites[i % pin.sites.size()];
        frame.span(ATV::kAtom_atomic_number)[i] = site.number;
        frame.span(ATV::kAtom_mass)[i] = site.number == 1 ? 1 : 2 * site.number;
        x[i] = site.x;
        y[i] = site.y;
        z[i] = site.z;
    }
    const cpu::NDDOSystem system(frame, 0, 1, pin.method);
    auto device = ATV::cpu::to_cuda(frame);
    const ATV::detail::ScopeExit cleanup([&] { ATV::cuda::destroy(device); });
    gpu::NddoWorkspace work(pin.method);
    if constexpr (ATV::cuda::kPrecisionMode != ATV::cuda::PrecisionMode::Double)
    {
        EXPECT_THROW(work.ensure(device, nullptr), std::invalid_argument);
        return;
    }
    work.ensure(device, nullptr);
    const int n = system.n_orbitals;
    ASSERT_EQ(work.n, n);
    std::vector<double> dense(n * n);
    std::vector<double> packed(n * (n + 1) / 2);
    std::vector<double> charges(count);
    for (int i = 0; i < n; ++i)
        dense[i * (n + 1)] = pin.diagonal[i % pin.diagonal.size()];
    for (bool hybrid : {false, true})
    {
        if (hybrid)
        {
            std::size_t k = 0;
            for (const auto& atom : system.atoms)
            {
                const int s = atom.first_ao;
                for (int p = s + 1; p <= atom.last_ao; ++p)
                    dense[s * n + p] = dense[p * n + s] = pin.sp[k++ % pin.sp.size()];
            }
        }
        for (int i = 0; i < n; ++i)
            std::copy_n(dense.data() + i * n, i + 1, packed.data() + cpu::packed_index(i, 0));
        cpu::atomic_charges_from_packed_density(system, packed, charges);
        const auto expected = cpu::internal::nddo_dipole(system, packed, charges, x, y, z);

        gpu::NddoMetrics metrics{};
        metrics.verdict = ATV::Verdict::Converged;
        std::fill_n(metrics.dipole_debye, 3, 10.); // the previous result must not accumulate
        ASSERT_EQ(cudaMemcpy(work.metrics, &metrics, sizeof(metrics), cudaMemcpyHostToDevice), cudaSuccess);
        ASSERT_EQ(cudaMemcpy(work.p, dense.data(), dense.size() * sizeof(double), cudaMemcpyHostToDevice), cudaSuccess);
        work.publish(device, nullptr, false);
        work.result.converged = true;
        work.download(nullptr);
        ASSERT_TRUE(work.result.dipole_debye);
        for (int j = 0; j < 3; ++j)
        {
            const double component = (*work.result.dipole_debye)[j];
            EXPECT_NEAR(component, expected[j], std::max(1e-10, 1e-9 * std::abs(expected[j])));
            // OpenMOPAC 23.2.5, OUT in 0.001 D steps and AUX norm, inputs in records().
            if (copies == 1)
                EXPECT_NEAR(component, hybrid ? pin.sum[j] : pin.point[j], 6e-4);
        }
        const double norm = std::hypot(expected[0], expected[1], expected[2]);
        EXPECT_NEAR(*work.result.dipole_norm_debye(), norm, std::max(1e-10, 1e-9 * norm));
        if (copies == 1 && hybrid)
            EXPECT_NEAR(*work.result.dipole_norm_debye(), pin.norm, 1e-5);
        work.discard();
        EXPECT_FALSE(work.result.dipole_debye);
    }
}

TEST(NddoDipole, NddoDipoleMatchesFixedDensitiesAndPackedCpu)
{
    for (const auto& pin : records())
    {
        SCOPED_TRACE(ATV::semiempirical::nddo_method_name(pin.method));
        SCOPED_TRACE(pin.sites.size());
        check_publication(pin, 1);
    }
}

TEST(NddoDipole, NddoDipoleCombinesPartialBlocks) { check_publication(records().front(), 90); }
} // namespace
