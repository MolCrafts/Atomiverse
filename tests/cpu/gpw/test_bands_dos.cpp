/// @file tests/cpu/gpw/test_bands_dos.cpp
/// @brief Parameter guards of `Bands::compute` and `Dos::compute`
///        (cpu/gpw/bands_dos.h). No full SCF.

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

// ── Bands ─────────────────────────────────────────────────────────────────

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
