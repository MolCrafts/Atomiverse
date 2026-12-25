#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cuda/gpw/internal/spectra.cuh"

#include <gtest/gtest.h>

namespace {
using namespace ATV::cpu::gpw;
using namespace ATV::cpu::gpw::internal;
using ATV::cuda::gpw::internal::FrozenPath;
using ATV::cuda::gpw::internal::MeshDos;

TEST(FrozenPath, EnqueueProjectsBothPotentialsInRequestedOrder) {
    const double center[]{4, 4, 4};
    const GaussianBasis basis(molrs::Element::H, "DZV-GTH-PADE");
    const GthPotential pot(molrs::Element::H, "GTH-PADE-q1");
    const GpwGeometry geometry({GpwAtom(center, basis, pot, 1)}, {8, 8, 8}, 35,
                               1e-8, true, GpwGridTables::none);
    Bands path;
    path.kfrac = {{0.25, 0, 0}, {0, 0, 0}};
    FrozenPath stage(nullptr, geometry, path, 1e-8, 1e-8, 1, 1, false);
    thrust::device_vector<double> a(geometry.grid.npts(), 0.0),
        b(a.size(), 0.01);
    stage.enqueue(a.data().get(), b.data().get());
    const auto result = stage.retrieve(GpwResult{});
    EXPECT_EQ(result.kfrac, path.kfrac);
    const int mesh[]{1, 1, 1};
    const auto points =
        sample_kpoints(mesh, false, path.kfrac, std::array{1., 1.});
    const auto& ao = geometry.ao;
    std::vector<CplxMatrix> s, t;
    build_overlap_kinetic_k(ao.basis, ao.radii, geometry.cell.data(), ao.mimg,
                            1e-12, points, s, t);
    const auto grid =
        build_kpoint_basis_grid(geometry.grid, ao.basis, points, 1e-8);
    const std::vector<double> shift(a.size(), 0.01);
    for (size_t k = 0; k < points.size(); ++k) {
        const KOrth orth(s[k], 1e-8);
        const auto alpha = diagonalize_k(t[k], orth).first;
        t[k] += integrate_potential_k(grid, k, shift);
        const auto beta = diagonalize_k(t[k], orth).first;
        ASSERT_EQ(result.eigenvalues_ha.at(k).size(), alpha.size());
        ASSERT_EQ(result.eigenvalues_beta_ha.at(k).size(), beta.size());
        for (size_t j = 0; j < alpha.size(); ++j) {
            EXPECT_NEAR(result.eigenvalues_ha[k][j], alpha[j],
                        std::max(1e-12, 1e-9 * std::abs(alpha[j])));
            EXPECT_NEAR(result.eigenvalues_beta_ha[k][j], beta[j],
                        std::max(1e-12, 1e-9 * std::abs(beta[j])));
        }
    }
}

TEST(MeshDos, ConstructorRejectsInsufficientOccupiedRank) {
    const std::array ranks{2, 1};
    EXPECT_THROW(MeshDos(nullptr, Dos{}, 2, ranks, 1, 2),
                 std::invalid_argument);
}

TEST(MeshDos, RetrievePreservesDeviceCountsThroughVbmOrFermi) {
    const std::array ranks{2, 1};
    const std::vector<double> rows{-0.2,  0.3, -0.1,  NAN,
                                   -0.15, 0.2, -0.12, NAN};
    const std::vector<double> params{0.25, 0.75, 0.01};
    thrust::device_vector<double> levels(rows.begin(), rows.end()),
        weights(params.begin(), params.end());
    Dos dos;
    dos.n_bins = 400;
    MeshDos stage(nullptr, dos, 2, ranks, 1, 1);
    for (bool metallic : {false, true}) {
        auto* w = weights.data().get();
        stage.enqueue(levels.data().get(), w, metallic ? w + 2 : nullptr);
        GpwResult scf;
        scf.e_fermi = metallic ? params.back() : 0;
        std::array<double, 2> counts;
        const auto r = stage.retrieve(scf, counts);
        EXPECT_DOUBLE_EQ(r.e_vbm_ha, -0.1);
        EXPECT_DOUBLE_EQ(r.e_cbm_ha, 0.2);
        EXPECT_DOUBLE_EQ(r.e_fermi_ha, scf.e_fermi);
        const double limit = metallic ? scf.e_fermi : r.e_vbm_ha;
        EXPECT_NEAR(counts[0],
                    integrate_dos_to(r.energy_ha, r.dos_alpha, limit), 1e-12);
        EXPECT_NEAR(counts[1], integrate_dos_to(r.energy_ha, r.dos_beta, limit),
                    1e-12);
        EXPECT_NEAR(r.n_elec_to_vbm, counts[0] + counts[1], 1e-12);
    }
}
} // namespace
