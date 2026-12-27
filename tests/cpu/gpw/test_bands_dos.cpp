/// @file tests/cpu/gpw/test_bands_dos.cpp
/// @brief Unit tests of cpu/gpw/bands_dos.h: the free DOS / gap math
///        (`gap_from_spectrum`, `gaussian_dos`, `integrate_dos_to`), the
///        band-path builder of `Bands` and the parameter guards of
///        `Bands::compute` / `Dos::compute`. No full SCF (that lives in
///        regressions/gpw/bands-dos).

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/bands_dos.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/molpy.hpp"

using namespace ATV::cpu::gpw;

// ── Free functions ────────────────────────────────────────────────────────

TEST(BandsDos, GapFromSpectrumLocatesIndirectGap) {
    // 3 k-points, 3 bands; n_occ=2.
    // k0: -1, -0.1, 1.0  → VBM candidate -0.1
    // k1: -1, -0.5, 0.2  → CBM 0.2
    std::vector<std::vector<double>> evals = {
        {-1.0, -0.1, 1.0},
        {-1.0, -0.5, 0.2},
        {-1.0, -0.1, 0.2}, // Tied extrema retain the first indices.
    };
    double e_vbm = 0, e_cbm = 0;
    int vk = -1, ck = -1, vb = -1, cb = -1;
    const double gap =
        gap_from_spectrum(evals, /*n_occ=*/2, e_vbm, e_cbm, vk, ck, vb, cb);
    EXPECT_NEAR(e_vbm, -0.1, 1e-12);
    EXPECT_NEAR(e_cbm, 0.2, 1e-12);
    EXPECT_NEAR(gap, 0.3, 1e-12);
    EXPECT_EQ(vk, 0);
    EXPECT_EQ(ck, 1);
    EXPECT_EQ(vb, 1);
    EXPECT_EQ(cb, 2);
}

TEST(BandsDos, GaussianDosSinglePeakIntegratesToTwiceItsWeight) {
    // One eigenvalue at 0 with weight 1 → ∫ D ≈ 2 (closed-shell factor).
    std::vector<double> evals = {0.0};
    std::vector<double> weights = {1.0};
    std::vector<double> energy, dos;
    const double sigma = 0.05;
    gaussian_dos(evals, weights, /*e_min=*/-1.0, /*e_max=*/1.0, /*n_bins=*/2001,
                 sigma, energy, dos);

    EXPECT_NEAR(integrate_dos_to(energy, dos, /*e_cut=*/1.0), 2.0, 1e-3);
}

TEST(BandsDos, GaussianDosResolvesUnequalWeights) {
    std::vector<double> energy, dos;
    gaussian_dos({-0.5, 0.5}, {0.25, 0.75}, -1, 1, 2001, 0.05, energy, dos);
    EXPECT_NEAR(integrate_dos_to(energy, dos, 0), 0.5, 1e-12);
    EXPECT_NEAR(integrate_dos_to(energy, dos, 1), 2, 1e-12);
}

TEST(BandsDos, GaussianDosScalesWithSpinDegeneracy) {
    std::vector<double> evals = {0.0};
    std::vector<double> weights = {1.0};
    std::vector<double> energy, dos;
    const double sigma = 0.05;
    gaussian_dos(evals, weights, /*e_min=*/-1.0, /*e_max=*/1.0, /*n_bins=*/2001,
                 sigma, energy, dos, /*spin_degeneracy=*/1.0);
    EXPECT_NEAR(integrate_dos_to(energy, dos, /*e_cut=*/1.0), 1.0, 1e-3);
}

TEST(BandsDos, IntegrateDosToStopsAtCutoff) {
    std::vector<double> evals = {0.0};
    std::vector<double> weights = {1.0};
    std::vector<double> energy, dos;
    const double sigma = 0.05;
    gaussian_dos(evals, weights, /*e_min=*/-1.0, /*e_max=*/1.0, /*n_bins=*/4001,
                 sigma, energy, dos);
    EXPECT_DOUBLE_EQ(integrate_dos_to({0, 1, 2}, {0, 2, 4}, 1.5), 2.25);
    EXPECT_NEAR(integrate_dos_to(energy, dos, /*e_cut=*/0.0), 1.0, 2e-2);
    EXPECT_NEAR(integrate_dos_to(energy, dos, /*e_cut=*/-1.0), 0.0, 1e-6);
}

// ── Bands ─────────────────────────────────────────────────────────────────

TEST(Bands, SetDiamondPathIncludesGammaAndX) {
    Bands bands;
    bands.set_diamond_path(4);
    ASSERT_GE(bands.kfrac.size(), 5u);

    auto near = [](const std::array<double, 3>& a,
                   const std::array<double, 3>& b, double tol = 1e-12) {
        return std::abs(a[0] - b[0]) < tol && std::abs(a[1] - b[1]) < tol
               && std::abs(a[2] - b[2]) < tol;
    };

    const std::array<double, 3> G{0, 0, 0};
    const std::array<double, 3> X{0.5, 0.0, 0.5};
    bool has_G = false, has_X = false;
    for (const auto& k : bands.kfrac) {
        if (near(k, G))
            has_G = true;
        if (near(k, X))
            has_X = true;
    }
    EXPECT_TRUE(has_G);
    EXPECT_TRUE(has_X);
    // n_seg=4 → 4 samples per segment; 5 segments with shared joins:
    // start + 5*(4-1) = 1 + 15 = 16.
    ASSERT_EQ(bands.kfrac.size(), 16u);
    EXPECT_EQ(bands.kfrac[12], G);
}

TEST(Bands, ComputeRejectsDispersion) {
    const double L = 8.0;
    // H2 in an L-Bohr cube; Frame speaks Å.
    const double b2a = ATV::units::kBohrInAngstrom;
    ATV::cpu::Frame h2(2);
    const double xs[2] = {0.5 * L - 0.7, 0.5 * L + 0.7};
    for (int i = 0; i < 2; ++i) {
        h2.span(ATV::kAtom_atomic_number)[i] = 1;
        h2.span(ATV::kAtom_x)[i] = xs[i] * b2a;
        h2.span(ATV::kAtom_y)[i] = 0.5 * L * b2a;
        h2.span(ATV::kAtom_z)[i] = 0.5 * L * b2a;
    }
    h2.box = ATV::cpu::Box::cubic(L * b2a);

    // Multigrid / DFT+U / dispersion throw in Bands before SCF; d3 is the
    // lightest product-illegal flag that still builds on the k path.
    GpwDft disp{{Kind{molrs::Element::H,
                      GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                      GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
                /*cutoff_ry=*/80.0,
                ATV::cpu::xc::XCType::PADE};
    disp.n_occ = 1;
    disp.max_iter = 1;
    disp.k_mesh[0] = disp.k_mesh[1] = disp.k_mesh[2] = 2;
    disp.d3 = true;
    disp.local_pp_on_grid = true;
    disp.build(h2);

    Bands bands;
    bands.n_bands = 2;
    bands.set_diamond_path(2);
    EXPECT_THROW(bands.compute(disp, h2), std::invalid_argument);
}

namespace {
struct UnbuiltHydrogen {
    GpwDft method{{Kind{molrs::Element::H,
                        GaussianBasis(molrs::Element::H, "DZV-GTH-PADE"),
                        GthPotential(molrs::Element::H, "GTH-PADE-q1")}},
                  50.0,
                  ATV::cpu::xc::XCType::PADE};
    ATV::cpu::Frame frame{2};
    UnbuiltHydrogen() {
        method.n_occ = 1;
        method.local_pp_on_grid = true;
        frame.box = ATV::cpu::Box::cubic(8.0);
        for (int i = 0; i < 2; ++i) {
            frame.span(ATV::kAtom_atomic_number)[i] = 1;
            frame.span(ATV::kAtom_x)[i] = i * 0.74;
            frame.span(ATV::kAtom_y)[i] = frame.span(ATV::kAtom_z)[i] = 0;
        }
    }
};
} // namespace

TEST(Bands, ComputeRejectsNonfinitePathBeforeScf) {
    auto [method, frame] = UnbuiltHydrogen{};
    Bands bands;
    for (double bad : {std::numeric_limits<double>::quiet_NaN(),
                       std::numeric_limits<double>::infinity()}) {
        bands.kfrac = {{0, 0, 0}, {0.25, 0, bad}};
        try {
            bands.compute(method, frame);
            FAIL() << "expected invalid path";
        } catch (const std::invalid_argument& error) {
            EXPECT_NE(std::string(error.what()).find("kfrac[1]"),
                      std::string::npos);
        }
    }
}

TEST(Bands, ComputeRestoresGammaAfterFailedRun) {
    auto [method, frame] = UnbuiltHydrogen{};
    Bands bands;
    bands.n_bands = 2;
    // An unbuilt method fails inside run, after explicit Gamma selection.
    try {
        bands.compute(method, frame);
        FAIL() << "expected unbuilt method";
    } catch (const std::logic_error& error) {
        EXPECT_NE(std::string(error.what()).find("before build"),
                  std::string::npos);
    }
    EXPECT_TRUE(method.k_points.empty());
    EXPECT_TRUE(method.k_point_weights.empty());
}

// ── Dos ───────────────────────────────────────────────────────────────────

TEST(Dos, ComputeRejectsGammaOnlyMesh) {
    auto [method, frame] = UnbuiltHydrogen{};
    method.k_points = {{0.25, 0.25, 0.25}};
    method.k_point_weights = {3.0};
    method.k_mesh[1] = 3;
    const auto points = method.k_points;
    Dos dos;
    dos.k_mesh = 1;
    EXPECT_THROW(dos.compute(method, frame), std::invalid_argument);
    EXPECT_EQ(method.k_points, points);
    EXPECT_EQ(method.k_point_weights, std::vector<double>{3.0});
    EXPECT_EQ(method.k_mesh[1], 3);
}

TEST(Dos, ComputeUsesExplicitPointsInsteadOfGammaMesh) {
    auto [method, frame] = UnbuiltHydrogen{};
    method.k_points = {{0.25, 0.25, 0.25}};
    method.k_point_weights = {3.0};
    Dos dos;
    dos.k_mesh = 1;
    dos.use_method_k_list = true;
    try {
        dos.compute(method, frame);
        FAIL() << "expected unbuilt method";
    } catch (const std::logic_error& error) {
        EXPECT_NE(std::string(error.what()).find("before build"),
                  std::string::npos);
    }
    EXPECT_EQ(method.k_point_weights, std::vector<double>{3.0});
}

TEST(Dos, ComputeRejectsNonPositiveSigma) {
    Dos dos;
    dos.k_mesh = 2;
    dos.sigma_ha = 0.0;
    auto [method, frame] = UnbuiltHydrogen{};
    EXPECT_THROW(dos.compute(method, frame), std::invalid_argument);
}
