/// @file tests/cpu/gpw/internal/test_gpw_forces.cpp
/// @brief Unit tests of cpu/gpw/internal/gpw_forces.h: the fixed-density
///        force kernel `gpw_forces_at_density` (collinear UKS overload) on a
///        coarse H2 grid, no SCF.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include <omp.h>
#include <xtensor/generators/xbuilder.hpp>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/internal/collocate.h"
#include "atomiverse/cpu/gpw/internal/gpw_atom.h"
#include "atomiverse/cpu/gpw/internal/gpw_forces.h"
#include "atomiverse/cpu/gpw/internal/gpw_geometry.h"
#include "atomiverse/cpu/gpw/internal/gpw_workspace.h"
#include "atomiverse/cpu/gpw/internal/gth_integrals.h"
#include "atomiverse/cpu/linalg/density.h"

using namespace ATV;
using namespace ATV::cpu::gpw;
using ATV::cpu::linalg::RealMatrix;

namespace {

/// H2 in a cubic 12 Bohr cell — the cheapest frame GPW accepts.
cpu::Frame make_h2() {
    cpu::Frame f(2);
    constexpr double bohr2ang = 0.52917720859;
    const double x[2] = {5.5 * bohr2ang, 6.5 * bohr2ang};
    for (int i = 0; i < 2; ++i) {
        f.span(kAtom_atomic_number)[i] = 1;
        f.span(kAtom_mass)[i] = 1.008;
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_x)[i] = x[i];
        f.span(kAtom_y)[i] = 6.0 * bohr2ang;
        f.span(kAtom_z)[i] = 6.0 * bohr2ang;
    }
    f.box = cpu::Box::cubic(12.0 * bohr2ang);
    return f;
}

/// @brief Unconverged collinear H2 method on a 5 Ry grid.
GpwDft make_h2_uks_method() {
    const Kind H{molrs::Element::H,
                 GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                 GthPotential(molrs::Element::H, "GTH-PADE-q1")};
    GpwDft dft{{H}, /*cutoff_ry=*/5.0, cpu::xc::XCType::PADE};
    dft.max_iter = 1;
    dft.tol = 1e-6;
    dft.mix = 0.3;
    dft.n_alpha = dft.n_beta = 1;
    return dft;
}

/// @brief A shadow density that differs from the density a result cache and
///        a workspace were filled for.
///
/// `cache` holds one density, `workspace` holds NaN potentials that belong to
/// an auxiliary density, and `shadow_a` / `shadow_b` are the densities the
/// forces are asked for.
struct ShadowDensityCase {
    cpu::Frame frame;
    GpwDft method;
    std::optional<internal::GpwGeometry> geometry_storage;
    RealMatrix c;
    RealMatrix h;
    GpwResult cache;
    internal::GpwWorkspace workspace;
    RealMatrix shadow_a;
    RealMatrix shadow_b;

    ShadowDensityCase() : frame(make_h2()), method(make_h2_uks_method()) {
        method.build(frame);
        const auto atoms =
            internal::GpwDftAccess::atoms_from_frame(method, frame);
        geometry_storage.emplace(atoms, method.cell_bohr(), method.cutoff_ry,
                                 method.eps_default, !method.nonperiodic,
                                 internal::GpwGridTables::compact);
        const std::size_t nb = geometry().ao.nb();
        c = xt::zeros<double>({nb, std::size_t{1}});
        h = xt::zeros<double>({nb, nb});
        c(0, 0) = 1.0;
        for (std::size_t i = 0; i < nb; ++i)
            h(i, i) = 0.2;
        cache.P = xt::zeros<double>({nb, nb});
        cache.P_beta = xt::zeros<double>({nb, nb});
        cache.P(0, 0) = cache.P_beta(0, 0) = 1.0;
        // These potentials belong to an auxiliary density, not the shadow.
        workspace.veff_a.assign(geometry().grid.npts(),
                                std::numeric_limits<double>::quiet_NaN());
        workspace.veff_b = workspace.veff_a;
        workspace.v_es = workspace.veff_a;
        shadow_a = cache.P;
        shadow_b = cache.P_beta;
        if (nb > 1) {
            shadow_a(0, 0) = 0.6;
            shadow_a(1, 1) = 0.4;
        }
    }

    const internal::GpwGeometry& geometry() const { return *geometry_storage; }
};

} // namespace

TEST(GpwForces, ProjectMtReflectionsRequiresExactSpeciesAndCoordinatePairs) {
    auto frame = make_h2();
    frame.box = cpu::Box::cubic(10.);
    frame.span(kAtom_x)[0] = 4;
    frame.span(kAtom_x)[1] = 6;
    for (int i = 0; i < 2; ++i) {
        frame.span(kAtom_y)[i] = 5;
        frame.span(kAtom_z)[i] = 3;
    }
    const std::vector<std::array<double, 3>> raw{{1., 2., 3.}, {5., 6., 7.}};
    auto force = raw;
    ATV::cpu::gpw::internal::project_mt_reflections(frame, force);
    const std::vector<std::array<double, 3>> projected{{-2., 0., 5.},
                                                       {2., 0., 5.}};
    EXPECT_EQ(force, projected);
    frame.span(kAtom_y)[0] = 5.001;
    force = raw;
    ATV::cpu::gpw::internal::project_mt_reflections(frame, force);
    EXPECT_EQ(force, raw);
    frame.span(kAtom_y)[1] = 5.001;
    frame.span(kAtom_atomic_number)[1] = 8;
    ATV::cpu::gpw::internal::project_mt_reflections(frame, force);
    EXPECT_EQ(force, raw);
}

TEST(GpwForces, VppImagesSelectsNearestProjectorAcrossHalfCell) {
    internal::GpwAtom center;
    center.nonlocal.push_back({0, 0.5, 1, {2.5}});
    const GridBasisFunction s{{0.25}};
    const auto dz = internal::deriv_bf(s, 2);
    const double cell[] = {12., 11., 10.};
    const int images[] = {1, 1, 1};
    // The odd bra makes an image switch visible as a sign change. At
    // exactly half a cell, nearbyint rounds the image index to even.
    center.pos[2] = 5.;
    const double expected =
        0.5
        * gth_nonlocal(Prim{0.25, {}, {0, 0, 1}}, Prim{0.25}, center.pos,
                       center.nonlocal.front());
    ASSERT_GT(expected, 0.);
    EXPECT_DOUBLE_EQ(
        internal::vpp_images(dz, s, {&center}, cell, images, 1., false),
        expected);
    center.pos[2] = std::nextafter(5., 4.);
    EXPECT_NEAR(internal::vpp_images(dz, s, {&center}, cell, images, 1., false),
                expected, expected * 1e-13);
    center.pos[2] = std::nextafter(5., 6.);
    EXPECT_NEAR(internal::vpp_images(dz, s, {&center}, cell, images, 1., false),
                -expected, expected * 1e-13);
}

TEST(GpwForces, EnergyWeightedGammaUsesOnlyCanonicalOccupiedOrbitals) {
    // One doubly occupied orbital, as in the tilted H2 PBEsol case.
    const RealMatrix C = {{0.6, 0.8}, {-0.8, 0.6}};
    const std::vector<double> eps = {-0.5, 3.0};
    const auto P = cpu::linalg::build_density_matrix(C, 1, 2, 2.0);
    const auto W = internal::energy_weighted_gamma(C, eps, 1, 2.0);
    const auto empty = internal::energy_weighted_gamma(C, {}, 0, 1.0);
    const RealMatrix expected = {{0.72, -0.96}, {-0.96, 1.28}};
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            EXPECT_NEAR(P(i, j), expected(i, j), 1e-15);
            EXPECT_NEAR(W(i, j), eps[0] * expected(i, j), 1e-15);
            EXPECT_EQ(empty(i, j), 0.0);
        }
    }
}

TEST(GpwForces, GpwForcesAtDensityIsRepeatableAcrossThreadCounts) {
    ShadowDensityCase s;
    ASSERT_GT(s.geometry().ao.nb(), 1u);
    const auto expected = internal::gpw_forces_at_density(
        s.geometry(), s.method, s.shadow_a, s.c, s.h, s.shadow_b, s.c, s.h);
    for (int repeat = 0; repeat < 2; ++repeat) {
        const int original_threads = omp_get_max_threads();
        omp_set_num_threads(8);
        const auto actual = internal::gpw_forces_at_density(
            s.geometry(), s.method, s.shadow_a, s.c, s.h, s.shadow_b, s.c, s.h);
        omp_set_num_threads(original_threads);
        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t a = 0; a < actual.size(); ++a)
            for (int k = 0; k < 3; ++k) {
                EXPECT_TRUE(std::isfinite(actual[a][k]));
                EXPECT_NEAR(actual[a][k], expected[a][k], 1e-12);
            }
    }
}

TEST(GpwForces, GpwForcesAtDensityRejectsCacheOfAnotherDensity) {
    ShadowDensityCase s;
    ASSERT_GT(s.geometry().ao.nb(), 1u);
    EXPECT_THROW(internal::gpw_forces_at_density(
                     s.geometry(), s.method, s.shadow_a, s.c, s.h, s.shadow_b,
                     s.c, s.h, &s.cache, &s.workspace),
                 std::invalid_argument);
}
