#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/pcm.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{

TEST(Pcm, PrepareTransformsEveryTesseraFromCartesianDimensions)
{
    Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 8;
    frame.span(kAtom_x)[0] = frame.span(kAtom_y)[0] = frame.span(kAtom_z)[0] = 0;
    const AtomList atoms(frame, 0);
    const ShellList basis(atoms, BasisSet::Def2TZVPPD);
    xt::xtensor<double, 2> c2s;
    (void)IntegralWorkspace::overlap(basis, &c2s);
    ASSERT_GT(c2s.shape(0), c2s.shape(1));

    Pcm pcm(atoms.atoms, 78.4, 1.2, 0, 6);
    ASSERT_EQ(pcm.n_tesserae(), 6);
    pcm.prepare(basis.shells);
    const auto cart = pcm.update_nuclear_only().V_pcm;
    const auto expected = xt::linalg::dot(xt::transpose(c2s), xt::linalg::dot(cart, c2s));

    pcm.prepare(basis.shells, c2s);
    const auto spherical = pcm.update_nuclear_only().V_pcm;
    ASSERT_EQ(spherical.shape(0), expected.shape(0));
    ASSERT_EQ(spherical.shape(1), expected.shape(1));
    EXPECT_LT(xt::amax(xt::abs(spherical - expected))(), 1e-12);
}

// Two spheres slide through each other: with points cut off at the seam the energy has a step at every one of them,
// and the third difference of a step does not fall with the step length.
TEST(Pcm, UpdateNuclearOnlyIsSmoothInTheGeometry)
{
    for (const auto model : {SolventModel::CPCM, SolventModel::COSMO, SolventModel::IEFPCM})
    {
        const double x = model == SolventModel::COSMO ? 0.5 : 0.0;
        const auto energy = [&](double z) {
            return Pcm({{8, {0, 0, 0}}, {1, {0.2, 0.1, z}}}, 78.4, 1.2, x, 110, model).update_nuclear_only().delta_g_el;
        };
        constexpr double h = 0.004;
        double largest = 0;
        for (int i = 0; i < 150; ++i)
        {
            const double z = 1.6 + i * h;
            const double third = energy(z + 3 * h) - 3 * energy(z + 2 * h) + 3 * energy(z + h) - energy(z);
            largest = std::max(largest, std::abs(third));
        }
        EXPECT_LT(largest, 1e-5) << static_cast<int>(model);
    }
}

// Both spheres of a homonuclear pair put points on the seam plane, where they can coincide.
TEST(Pcm, ConstructorAcceptsCoincidingSurfacePoints)
{
    // Lebedev 6 points: the +z point of the lower sphere meets the −z point of the upper one.
    const double radius = 1.2 * bondi_radius_ang(1) * units::kAngstromInBohr;
    const Pcm pcm({{1, {0, 0, 0}}, {1, {0, 0, 2 * radius}}}, 78.4, 1.2, 0, 6, SolventModel::IEFPCM);
    EXPECT_EQ(pcm.n_tesserae(), 12);
    const double energy = pcm.update_nuclear_only().delta_g_el;
    const Pcm shifted({{1, {0, 0, 0}}, {1, {0, 0, 2 * radius + 1e-5}}}, 78.4, 1.2, 0, 6, SolventModel::IEFPCM);
    EXPECT_NEAR(energy, shifted.update_nuclear_only().delta_g_el, 1e-5);
}

TEST(Pcm, ConstructorRejectsLebedevOrderWithoutGaussianWidth)
{
    EXPECT_THROW(Pcm({{8, {0, 0, 0}}}, 78.4, 1.2, 0, 266), std::invalid_argument);
}

} // namespace ATV::cpu::scf::internal
