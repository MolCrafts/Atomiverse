/// @file tests/cpu/gpw/test_berry_polarization.cpp
/// @brief Compute guards of `BerryPolarization`
///        (cpu/gpw/berry_polarization.h). No SCF.

#include <cmath>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/unit_constants.h"
#include "atomiverse/cpu/gpw/berry_polarization.h"
#include "atomiverse/cpu/gpw/gaussian_basis.h"
#include "atomiverse/cpu/gpw/gpw.h"
#include "atomiverse/cpu/gpw/gth_potential.h"
#include "atomiverse/molpy.hpp"

using namespace ATV;
using namespace ATV::cpu::gpw;

namespace
{
constexpr double kA2B = ATV::units::kAngstromInBohr;

/// @brief One Si atom in a tetragonal cell (positions and box in Å).
ATV::cpu::Frame si_frame()
{
    const double a = 5.43 * kA2B;
    const double b2a = ATV::units::kBohrInAngstrom;
    ATV::cpu::Frame atoms(1);
    atoms.span(ATV::kAtom_atomic_number)[0] = 14;
    atoms.span(ATV::kAtom_x)[0] = 0.0;
    atoms.span(ATV::kAtom_y)[0] = 0.0;
    atoms.span(ATV::kAtom_z)[0] = 0.0;
    atoms.box = ATV::cpu::Box::orthorhombic(a / std::numbers::sqrt2 * b2a, a / std::numbers::sqrt2 * b2a, a * b2a);
    return atoms;
}

/// @brief The Si kind list used by the compute-guard tests.
std::vector<Kind> si_kinds()
{
    return {Kind{molrs::Element::Si, GaussianBasis(molrs::Element::Si, "DZVP-MOLOPT-GTH"),
                 GthPotential(molrs::Element::Si, "GTH-PBE-q4")}};
}

/// @brief A one-string request along x.
BerryPolarization x_string_request()
{
    BerryPolarization berry;
    berry.set_strings(1, 2);
    berry.set_directions({true, false, false});
    return berry;
}
} // namespace

TEST(BerryPolarization, SetStringsRejectsShortStrings)
{
    BerryPolarization berry;
    EXPECT_THROW(berry.set_strings(0, 4), std::invalid_argument);
    EXPECT_THROW(berry.set_strings(2, 1), std::invalid_argument);
    EXPECT_EQ(berry.k_perp(), 2);
    EXPECT_EQ(berry.k_string(), 4);
}

TEST(BerryPolarization, ComputeRejectsUnbuiltMethod)
{
    ATV::cpu::Frame atoms = si_frame();
    GpwDft method{si_kinds(), /*cutoff_ry=*/50.0, ATV::cpu::xc::XCType::PADE};
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::logic_error);
}

TEST(BerryPolarization, ComputeRejectsSmearing)
{
    ATV::cpu::Frame atoms = si_frame();
    GpwDft method{si_kinds(), /*cutoff_ry=*/50.0, ATV::cpu::xc::XCType::PADE};
    method.build(atoms);
    method.set_smearing(ATV::electronic::Smearing::fermi_dirac);
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::invalid_argument);
}

TEST(BerryPolarization, SetDirectionsRejectsEmptySelection)
{
    auto berry = x_string_request();
    EXPECT_THROW(berry.set_directions({false, false, false}), std::invalid_argument);
    EXPECT_EQ(berry.directions(), (std::array{true, false, false}));
}

TEST(BerryPolarization, ComputeRejectsChargedFilling)
{
    auto atoms = si_frame();
    GpwDft method{si_kinds(), 50.0, ATV::cpu::xc::XCType::PADE};
    method.build(atoms);
    method.set_spin(2, 1);
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::invalid_argument);
}

TEST(BerryPolarization, ComputeRejectsOpenAxis)
{
    auto atoms = si_frame();
    GpwDft method{si_kinds(), 50.0, ATV::cpu::xc::XCType::PADE};
    method.build(atoms);
    atoms.box = ATV::cpu::Box(atoms.box.cell(), {true, true, false});
    EXPECT_THROW((void)x_string_request().compute(method, atoms), std::invalid_argument);
}
