/// @file tests/cpu/gpw/test_berry_polarization.cpp
/// @brief Unit tests of cpu/gpw/berry_polarization.h: the string geometry
///        and the compute guards of `BerryPolarization`, and the free
///        functions `phase_from_link_dets` and `wrap_centered`. No SCF (that
///        lives in regressions/gpw/berry-phase and periodic-berry-gpw-uks).

#include <array>
#include <cmath>
#include <complex>
#include <set>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/berry_polarization.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw_solver.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/molpy.hpp"

using namespace ATV;
using namespace ATV::cpu::gpw;

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kA2B = 1.0 / 0.52917720859;

/// @brief One Si atom in a tetragonal cell (positions and box in Å).
ATV::cpu::Frame si_frame() {
    const double a = 5.43 * kA2B;
    const double b2a = ATV::units::kBohrInAngstrom;
    ATV::cpu::Frame atoms(1);
    atoms.span(ATV::kAtom_atomic_number)[0] = 14;
    atoms.span(ATV::kAtom_x)[0] = 0.0;
    atoms.span(ATV::kAtom_y)[0] = 0.0;
    atoms.span(ATV::kAtom_z)[0] = 0.0;
    atoms.box = ATV::cpu::Box::orthorhombic(a / std::sqrt(2.0) * b2a,
                                            a / std::sqrt(2.0) * b2a, a * b2a);
    return atoms;
}

/// @brief The Si kind list used by the compute-guard tests.
std::vector<Kind> si_kinds() {
    return {Kind{molrs::Element::Si,
                 GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
                 GthPotential(molrs::Element::Si, "GTH-PBE-q4")}};
}

/// @brief A one-string request along x.
BerryPolarization x_string_request() {
    BerryPolarization berry;
    berry.k_perp = 1;
    berry.k_string = 2;
    berry.directions = {true, false, false};
    return berry;
}
} // namespace

TEST(BerryPolarization, StringKpointsLaysOutStringMajorWithUniformSpacing) {
    BerryPolarization berry;
    berry.k_perp = 2;
    berry.k_string = 4;

    const auto kf = berry.string_kpoints(/*dir=*/2);
    ASSERT_EQ(kf.size(), 2u * 2u * 4u);

    for (int s = 0; s < 4; ++s) {
        for (int j = 0; j < 4; ++j) {
            const auto& f = kf[static_cast<std::size_t>(s * 4 + j)];
            EXPECT_NEAR(f[2], static_cast<double>(j) / 4.0, 1e-12);
            EXPECT_NEAR(f[0], kf[static_cast<std::size_t>(s * 4)][0], 1e-12);
            EXPECT_NEAR(f[1], kf[static_cast<std::size_t>(s * 4)][1], 1e-12);
            for (int d = 0; d < 3; ++d) {
                EXPECT_GE(f[static_cast<std::size_t>(d)], 0.0);
                EXPECT_LT(f[static_cast<std::size_t>(d)], 1.0);
            }
        }
    }

    std::set<std::pair<double, double>> perp;
    for (int s = 0; s < 4; ++s)
        perp.insert({kf[static_cast<std::size_t>(s * 4)][0],
                     kf[static_cast<std::size_t>(s * 4)][1]});
    EXPECT_EQ(perp.size(), 4u);
    EXPECT_TRUE(perp.count({0.0, 0.0}) == 1);
    EXPECT_TRUE(perp.count({0.5, 0.5}) == 1);
}

TEST(BerryPolarization, StringKpointsRunsAlongRequestedDirection) {
    BerryPolarization berry;
    berry.k_perp = 1;
    berry.k_string = 3;
    for (int dir = 0; dir < 3; ++dir) {
        const auto kf = berry.string_kpoints(dir);
        ASSERT_EQ(kf.size(), 3u);
        for (int j = 0; j < 3; ++j) {
            for (int d = 0; d < 3; ++d) {
                const double want =
                    (d == dir) ? static_cast<double>(j) / 3.0 : 0.0;
                EXPECT_NEAR(kf[static_cast<std::size_t>(j)]
                              [static_cast<std::size_t>(d)],
                            want, 1e-12);
            }
        }
    }
}

TEST(BerryPolarization, StringKpointsRejectsInvalidArguments) {
    BerryPolarization berry;
    EXPECT_THROW(berry.string_kpoints(-1), std::invalid_argument);
    EXPECT_THROW(berry.string_kpoints(3), std::invalid_argument);
    berry.k_perp = 0;
    EXPECT_THROW(berry.string_kpoints(0), std::invalid_argument);
    berry.k_perp = 2;
    berry.k_string = 1;
    EXPECT_THROW(berry.string_kpoints(0), std::invalid_argument);
}

TEST(BerryPolarization, PhaseFromLinkDetsSumsUnitPhases) {
    const std::complex<double> w = std::polar(1.0, kPi / 6.0);
    const double phi = phase_from_link_dets({w, w, w});
    EXPECT_NEAR(phi, kPi / 2.0, 1e-12);
}

TEST(BerryPolarization, PhaseFromLinkDetsIgnoresModulus) {
    const std::vector<std::complex<double>> dets = {
        std::polar(0.3, 0.4), std::polar(7.0, -1.1), std::polar(0.05, 0.9)};
    EXPECT_NEAR(phase_from_link_dets(dets), 0.4 - 1.1 + 0.9, 1e-12);
}

TEST(BerryPolarization, PhaseFromLinkDetsWrapsIntoMinusPiPi) {
    const std::complex<double> w = std::polar(1.0, 2.0 * kPi / 3.0);
    EXPECT_NEAR(phase_from_link_dets({w, w, w}), 0.0, 1e-12);
    const std::complex<double> v = std::polar(1.0, 3.0 * kPi / 4.0);
    EXPECT_NEAR(std::abs(phase_from_link_dets({v, v, v, v})), kPi, 1e-12);
}

TEST(BerryPolarization, PhaseFromLinkDetsRejectsDeadLinkOrEmpty) {
    EXPECT_THROW(phase_from_link_dets({}), std::invalid_argument);
    EXPECT_THROW(phase_from_link_dets({{1.0, 0.0}, {0.0, 0.0}}),
                 std::invalid_argument);
    EXPECT_THROW(phase_from_link_dets({{5e-13, 0.0}}), std::invalid_argument);
}

TEST(BerryPolarization, WrapCenteredMapsIntoCenteredInterval) {
    EXPECT_NEAR(wrap_centered(0.3, 1.0), 0.3, 1e-12);
    EXPECT_NEAR(wrap_centered(0.7, 1.0), -0.3, 1e-12);
    EXPECT_NEAR(wrap_centered(-0.7, 1.0), 0.3, 1e-12);
    EXPECT_NEAR(wrap_centered(1.0, 2.0), 1.0, 1e-12);
    EXPECT_NEAR(wrap_centered(1.1, 2.0), -0.9, 1e-12);
}

TEST(BerryPolarization, WrapCenteredRejectsZeroQuantum) {
    EXPECT_THROW(wrap_centered(0.1, 0.0), std::invalid_argument);
}

TEST(BerryPolarization, ComputeRejectsSmearing) {
    ATV::cpu::Frame atoms = si_frame();
    GpwDft method{si_kinds(), /*cutoff_ry=*/50.0, ATV::cpu::xc::XCType::PADE};
    method.n_occ = 2;
    method.build(atoms);
    const BerryPolarization berry = x_string_request();

    method.smearing = ATV::electronic::Smearing::fermi_dirac;
    method.degauss = 0.02;
    EXPECT_THROW(berry.compute(method, atoms), std::invalid_argument);
}

TEST(BerryPolarization, ComputeRejectsEmptyOccupiedManifold) {
    ATV::cpu::Frame atoms = si_frame();
    GpwDft method{si_kinds(), /*cutoff_ry=*/50.0, ATV::cpu::xc::XCType::PADE};
    method.n_occ = 2;
    method.build(atoms);
    const BerryPolarization berry = x_string_request();

    method.smearing = ATV::electronic::Smearing::none;
    method.n_occ = 0;
    // rebuild validation for empty occ is on compute, not build if already built
    EXPECT_THROW(berry.compute(method, atoms), std::invalid_argument);

    // Collinear UKS empty manifold (n_alpha + n_beta == 0) is also rejected.
    method.n_alpha = 0;
    method.n_beta = 0;
    method.n_occ = 0;
    EXPECT_THROW(berry.compute(method, atoms), std::invalid_argument);
    EXPECT_FALSE(method.is_uks());
}
