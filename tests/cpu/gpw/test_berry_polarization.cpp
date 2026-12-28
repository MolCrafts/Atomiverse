/// @file tests/cpu/gpw/test_berry_polarization.cpp
/// @brief Compute guards of `BerryPolarization`
///        (cpu/gpw/berry_polarization.h). No SCF.

#include <cmath>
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
