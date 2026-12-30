/// @file tests/cpu/planewave/test_pw_parameters.cpp
/// @brief Unit tests of `cpu::pw::PWParameters` (cpu/planewave/pw_parameters.h)
///        through `cpu::pw::PW`. No SCF.

#include "atomiverse/cpu/planewave/pw_parameters.h"

#include <array>
#include <limits>
#include <memory>
#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/cpu/planewave/pw.h"

using ATV::cpu::pw::GthPseudopotential;
using ATV::cpu::pw::PW;
using ATV::electronic::Smearing;

namespace
{
constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

PW hydrogen(double ecut_ry = 6)
{
    return PW{{std::make_shared<GthPseudopotential>(molrs::Element::H, "GTH-PBE-q1")}, ecut_ry};
}

ATV::cpu::Frame hydrogen_atoms(int count)
{
    ATV::cpu::Frame frame(count);
    for (int i = 0; i < count; ++i)
    {
        frame.span(ATV::kAtom_atomic_number)[i] = 1;
        frame.span(ATV::kAtom_x)[i] = 0.74 * i;
    }
    frame.box = ATV::cpu::Box::cubic(3.0);
    return frame;
}
} // namespace

TEST(PWParameters, ConstructorRejectsBadCutoff)
{
    for (const double ecut : {0.0, -6.0, kNan, kInf})
        EXPECT_THROW(hydrogen(ecut), std::invalid_argument);
}

TEST(PWParameters, SettersRejectValuesOutsideTheirRange)
{
    PW pw = hydrogen();
    for (const double bad : {0.0, -1.0, kNan, kInf})
    {
        EXPECT_THROW(pw.set_convergence(bad), std::invalid_argument);
        EXPECT_THROW(pw.set_mixing(bad), std::invalid_argument);
        EXPECT_THROW(pw.set_smearing(Smearing::gaussian, bad), std::invalid_argument);
    }
    EXPECT_THROW(pw.set_max_iter(0), std::invalid_argument);
    EXPECT_THROW(pw.set_mixing(0.7, 0), std::invalid_argument);
    EXPECT_THROW(pw.set_smearing(Smearing::methfessel_paxton, 0.02, 0), std::invalid_argument);
    EXPECT_THROW(pw.set_extra_bands(-1), std::invalid_argument);
    for (const auto& grid : {std::array{0, 0, 0}, std::array{24, 25, 24}, std::array{24, 24, -2}})
        EXPECT_THROW(pw.set_grid(grid), std::invalid_argument);
    EXPECT_EQ(pw.tol(), 1e-6);
    EXPECT_EQ(pw.smearing(), Smearing::none);
    EXPECT_FALSE(pw.fft_grid());
}

TEST(PWParameters, SetKPointsRejectsEmptyAxisAndKeepsTheMesh)
{
    PW pw = hydrogen();
    EXPECT_EQ(pw.k_points().mesh, (std::array{1, 1, 1}));
    const ATV::electronic::MonkhorstPack mesh{{2, 1, 3}, true, false};
    pw.set_k_points(mesh);
    EXPECT_EQ(pw.k_points(), mesh);
    EXPECT_THROW(pw.set_k_points({{2, 0, 2}}), std::invalid_argument);
    EXPECT_THROW(pw.set_k_points({{2, 2, 3}, false, true, std::array{0, 1, 2}}), std::invalid_argument);
    EXPECT_EQ(pw.k_points(), mesh);
}

TEST(PWParameters, SetSpinRejectsMultiplicityWithoutPolarization)
{
    PW pw = hydrogen();
    EXPECT_THROW(pw.set_spin(false, 2), std::invalid_argument);
    EXPECT_THROW(pw.set_spin(true, 0), std::invalid_argument);
    EXPECT_NO_THROW(pw.set_spin(false, 1));
}

TEST(PWParameters, SetSpinDerivesLowestMultiplicityFromElectronCount)
{
    for (const int atoms : {1, 2})
    {
        PW pw = hydrogen();
        pw.set_spin(true);
        pw.set_max_iter(1);
        EXPECT_EQ(pw.calc_energy(hydrogen_atoms(atoms)).magnetization, atoms % 2) << atoms;
    }
}
