/// @file tests/cuda/semiempirical/test_nddo_orbitals.cu
/// @brief Spectra of fixed molecular densities without an SCF loop.
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/semiempirical/nddo_fock.h"
#include "atomiverse/cpu/semiempirical/nddo_hcore.h"
#include "atomiverse/cpu/semiempirical/nddo_matrix.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/semiempirical/internal/nddo_workspace.cuh"
#include "support/reference.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

#ifdef ATV_CUDA_PRECISION_DOUBLE
namespace
{
namespace cpu = ATV::cpu::semiempirical;
using Method = ATV::semiempirical::SemiEmpiricalMethod;

struct Channel
{
    std::vector<double> density, levels, occupations;
    double gap = 0;
    void read(atv_test::Reference& in) { in(density, levels, occupations, gap); }
};

// OpenMOPAC 23.2.5 AUX, archive b8e7e3a61c:tools/tb_oracle/inputs/mopac/.
// Water: live-23.2.5 and mndo-pm3-23.2.5, <method>-water.aux.txt:76-86.
// Doublet: uhf-23.2.5/outputs/ch3.aux.txt:91-112. Each record includes the
// input Z, xyz [A], packed densities, levels [eV], occupations and frontier gap.
TEST(NddoOrbitals, DownloadOrbitalsMatchesFixedDensitySpectra)
{
    atv_test::Reference in("nddo_orbitals");
    for (const auto& [method, mult] :
         {std::pair{Method::AM1, 1}, {Method::RM1, 1}, {Method::MNDO, 1}, {Method::PM3, 1}, {Method::AM1, 2}})
    {
        SCOPED_TRACE(testing::Message() << static_cast<int>(method) << " multiplicity " << mult);
        std::vector<int> z;
        std::vector<double> xyz;
        Channel first;
        Channel beta;
        in(z, xyz, first);
        ATV::cpu::Frame frame(static_cast<int>(z.size()));
        for (std::size_t i = 0; i < z.size(); ++i)
        {
            frame.span(ATV::kAtom_atomic_number)[i] = z[i];
            frame.span(ATV::kAtom_mass)[i] = 1;
            frame.span(ATV::kAtom_x)[i] = xyz[3 * i];
            frame.span(ATV::kAtom_y)[i] = xyz[3 * i + 1];
            frame.span(ATV::kAtom_z)[i] = xyz[3 * i + 2];
        }
        auto total = first.density;
        if (mult == 1)
        {
            for (double& p : first.density)
                p *= .5;
        }
        else
        {
            in(beta);
            for (std::size_t i = 0; i < total.size(); ++i)
                total[i] += beta.density[i];
        }
        const cpu::NDDOSystem system(frame, 0, mult, method);
        const int n = system.n_orbitals;
        const auto core = cpu::NDDOHCoreBuilder{}.build(system, frame);
        cpu::NDDODiagonalizer diagonalizer;
        diagonalizer.build(n);
        ATV::cuda::semiempirical::internal::NddoWorkspace work(method);
        work.unpaired = mult - 1;
        auto device = ATV::cpu::to_cuda(frame);
        work.ensure(device, nullptr);
        ATV::cuda::Context ctx{};
        work.standalone_neighbors.build(ctx, device);
        work.standalone_neighbors.launch(ctx, device);
        work.prepare(device, ctx, 1);
        const auto size = static_cast<std::size_t>(n);
        auto dense = ATV::cpu::linalg::RealMatrix::from_shape({size, size});
        const auto upload = [&](const auto& packed, int plane) {
            cpu::NDDOMatrixBuilder{}.packed_to_dense(packed, n, dense);
            ASSERT_EQ(cudaMemcpy(work.p + plane * n * n, dense.data(), n * n * sizeof(double), cudaMemcpyHostToDevice),
                      cudaSuccess);
        };
        upload(total, 0);
        if (mult > 1)
        {
            upload(first.density, 1);
            upload(beta.density, 2);
        }
        work.fock(device, nullptr);
        work.check(nullptr);
        work.download_orbitals(nullptr);
        work.standalone_neighbors.destroy(ctx, device);
        ATV::cuda::destroy(device);
        const auto check = [&](const Channel& ref, int count, const auto& levels, const auto& occupations, double gap) {
            const auto fock = cpu::NDDOFockBuilder{}.build(system, frame, core.packed_hcore, total, ref.density);
            std::vector<double> energies;
            std::vector<double> filling;
            const double cpu_gap = diagonalizer.spectrum_packed(fock, count, mult == 1 ? 2 : 1, energies, filling);
            ASSERT_EQ(levels.size(), energies.size());
            ASSERT_EQ(levels.size(), ref.levels.size());
            EXPECT_EQ(occupations, ref.occupations);
            EXPECT_EQ(occupations, filling);
            for (std::size_t i = 0; i < levels.size(); ++i)
            {
                EXPECT_NEAR(levels[i], ref.levels[i], 1e-5) << i;
                EXPECT_NEAR(levels[i], energies[i], std::max(1e-10, 1e-9 * std::abs(energies[i]))) << i;
            }
            EXPECT_NEAR(gap, ref.gap, 1e-5);
            EXPECT_NEAR(gap, cpu_gap, std::max(1e-10, 1e-9 * std::abs(cpu_gap)));
        };
        const auto& r = work.result;
        if (mult == 1)
        {
            check(first, system.n_alpha, r.orbital_energies_ev, r.occupations, r.homo_lumo_gap_ev);
        }
        else
        {
            check(first, system.n_alpha, r.alpha_orbital_energies_ev, r.alpha_occupations, r.alpha_homo_lumo_gap_ev);
            check(beta, system.n_beta, r.beta_orbital_energies_ev, r.beta_occupations, r.beta_homo_lumo_gap_ev);
        }
        work.discard();
        EXPECT_TRUE(r.orbital_energies_ev.empty() && r.occupations.empty() && std::isnan(r.homo_lumo_gap_ev));
        EXPECT_TRUE(r.alpha_orbital_energies_ev.empty() && r.alpha_occupations.empty() &&
                    std::isnan(r.alpha_homo_lumo_gap_ev));
        EXPECT_TRUE(r.beta_orbital_energies_ev.empty() && r.beta_occupations.empty() &&
                    std::isnan(r.beta_homo_lumo_gap_ev));
    }
}
} // namespace
#endif
