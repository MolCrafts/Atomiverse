#include "atomiverse/core/units.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/pcm.h"

#include <algorithm>
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>
#include <stdexcept>
#include <xtensor-blas/xlinalg.hpp>

namespace ATV::cpu::scf::internal
{

TEST(Pcm, FreezeGivesTheUniformModeWorkAndVerticalResponse)
{
    // Six points on a sphere have four neighbours at sqrt(2)a and one
    // opposite. Summing the Lange-Herbert kernel row gives this eigenvalue.
    const double a = 1.2 * 1.10 * units::kAngstromInBohr;
    const double xi = 4.84566077868 / (a * std::sqrt(4 * units::pi / 6));
    const double eigenvalue = xi * std::sqrt(2 / units::pi) + 4 * std::erf(xi * a) / (std::numbers::sqrt2 * a) +
                              std::erf(std::numbers::sqrt2 * xi * a) / (2 * a);
    // Convolve the normalized s density with the Gaussian surface charge.
    const double alpha = 0.5;
    const double coeff = native::phys_norm(alpha);
    const native::Shell shell{1, &alpha, &coeff, {0, 0, 0}, 0, 0};
    const double b = -std::erf(std::sqrt(2 * alpha * xi * xi / (2 * alpha + xi * xi)) * a) / a;
    const double nuclear = std::erf(xi * a) / a;
    const double v0 = nuclear + 0.25 * b;
    const double v1 = nuclear + 1.5 * b;
    const double slow = -0.25 * v0 / eigenvalue; // eps_static=4, eps_optical=2
    const double fast = -0.5 * v1 / eigenvalue;
    const double work = -3 * slow * v0;

    Pcm reference({{1, {0, 0, 0}}}, 4, 1.2, 0, 6);
    reference.prepare({shell});
    const auto frozen = reference.freeze({{0.25}}, 2);
    EXPECT_NEAR(frozen->work, work, 1e-13);
    Pcm target({{1, {0, 0, 0}}}, 4, 1.2, 0, 6, SolventModel::CPCM, frozen);
    target.prepare({shell});
    EXPECT_THROW((void)target.freeze({{1.5}}, 2), std::invalid_argument);
    const auto result = target.update({{1.5}});
    EXPECT_NEAR(result.delta_g_el, work + 6 * v1 * (slow + 0.5 * fast), 1e-13);
    EXPECT_NEAR(result.V_pcm(0, 0), 6 * b * (slow + fast), 1e-13);
    ASSERT_EQ(target.last_charges().size(), 6u);
    for (double q : target.last_charges())
        EXPECT_NEAR(q, slow + fast, 1e-13);
}

// Six equal Lebedev weights give one row sum: self, four perpendicular points and the antipode.
// Coulomb convolution of normalized Gaussians gives erf(ξ_eff r)/r (Lange & Herbert, Table II).
TEST(Pcm, UpdateNuclearOnlyUsesGaussianSurfacePotential)
{
    const double radius = 1.2 * bondi_radius_ang(1) * units::kAngstromInBohr;
    const double xi = 4.84566077868 / (radius * std::sqrt(4 * units::pi / 6));
    const double row = std::sqrt(2 / units::pi) * xi + 4 * std::erf(xi * radius) / (std::numbers::sqrt2 * radius) +
                       std::erf(std::numbers::sqrt2 * xi * radius) / (2 * radius);
    const double potential = std::erf(xi * radius) / radius;
    const Pcm pcm({{1, {0, 0, 0}}}, 2, 1.2, 0, 6);
    EXPECT_NEAR(pcm.update_nuclear_only().delta_g_el, -1.5 * potential * potential / row, 1e-13);
}

TEST(Pcm, UpdateContractsNormalizedGaussianDensity)
{
    const double radius = 1.2 * bondi_radius_ang(1) * units::kAngstromInBohr;
    const double xi = 4.84566077868 / (radius * std::sqrt(4 * units::pi / 6));
    constexpr double a = 0.25;
    const double norm = native::phys_norm(a);
    Pcm pcm({{1, {0, 0, 0}}}, 2, 1.2, 0, 6);
    pcm.prepare({{1, &a, &norm, {0, 0, 0}, 0, 0}});
    const double nuclear = std::erf(xi * radius) / radius;
    const double electronic = std::erf(std::sqrt(2 * a * xi * xi / (2 * a + xi * xi)) * radius) / radius;
    const double ratio = (nuclear - electronic) / nuclear;
    const double bare = pcm.update_nuclear_only().delta_g_el;
    const auto result = pcm.update({{1.0}});
    EXPECT_NEAR(result.delta_g_el, bare * ratio * ratio, 1e-13);
    EXPECT_NEAR(result.V_pcm(0, 0), -2 * bare * ratio * electronic / nuclear, 1e-13);
}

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
