/// @file tests/cpu/finite_element/test_weak_form.cpp
/// @brief Unit tests of the weak forms (cpu/finite_element/weak_form.h): the
///        element matrix does the work of the closed-form energy density.

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "atomiverse/cpu/finite_element/element.h"
#include "atomiverse/cpu/finite_element/weak_form.h"

using ATV::Vec3;
using namespace ATV::cpu::fem;

namespace
{

constexpr double kVolume = 0.7;
using Tensor = std::array<std::array<double, 3>, 3>;

/// Gradients of the linear tetrahedron at its reference position.
std::array<Vec3, 4> gradients()
{
    std::array<Vec3, 4> out;
    LinearTetrahedron{}.gradients({}, out);
    return out;
}

} // namespace

TEST(Elasticity, ConstructorRejectsUnphysicalModuli)
{
    EXPECT_THROW(Elasticity(0, 0.3), std::invalid_argument);
    EXPECT_THROW(Elasticity(1, 0.5), std::invalid_argument);
    EXPECT_THROW(Elasticity(1, -1), std::invalid_argument);
    EXPECT_NO_THROW(Elasticity(1, 0));
}

TEST(Elasticity, ConstructorSelectsVolumeRule)
{
    EXPECT_EQ(Elasticity(2.998, 0.499).volumetric_strain(), VolumetricStrain::Element);
    const Elasticity material(2.998, 0.499, VolumetricStrain::Nodal);
    EXPECT_EQ(material.volumetric_strain(), VolumetricStrain::Nodal);
    EXPECT_THROW(Elasticity(1, 0, static_cast<VolumetricStrain>(-1)), std::invalid_argument);
}

TEST(Elasticity, BulkModulusMatchesHydrostaticCompression)
{
    // Isotropic Hooke's law gives B = E / (3 (1 − 2ν)). As ν approaches −1,
    // B approaches E/9 even though λ and μ diverge with opposite signs.
    const Elasticity material(2.998, 0.499, VolumetricStrain::Nodal);
    EXPECT_NEAR(material.bulk_modulus(), 1499.0 / 3, 1e-12 * (1499.0 / 3));
    const Elasticity auxetic(9, std::nextafter(-1.0, 0.0), VolumetricStrain::Nodal);
    EXPECT_NEAR(auxetic.bulk_modulus(), 1, 1e-12);
}

TEST(Elasticity, AddNodalKeepsOnlyDeviatoricStress)
{
    // On the reference tetrahedron ux at node 1 gives ε = diag(1,0,0).
    // For μ=1 its deviatoric stress is diag(4/3,-2/3,-2/3).
    std::vector<double> matrix(144);
    const auto gradient = gradients();
    Elasticity(2.998, 0.499, VolumetricStrain::Nodal).add(gradient, kVolume, matrix);
    for (int r = 0; r < 12; ++r)
    {
        const double stress = r % 3 == 0 ? 4.0 / 3 : -2.0 / 3;
        const double expected = kVolume * stress * gradient[r / 3][r % 3];
        EXPECT_NEAR(matrix[12 * r + 3], expected, 1e-12 * kVolume);
    }
}

TEST(Elasticity, AddMatchesWorkOfUniformStrain)
{
    // u = A x and v = B x: vᵀ K u = V (λ tr A tr B + 2 μ sym A : sym B).
    const Tensor a{{{1, 2, -1}, {0, 3, 4}, {5, -2, 2}}};
    const Tensor b{{{-2, 1, 0}, {3, 1, -1}, {2, 2, 4}}};
    const double e = 10;
    const double nu = 0.25;
    const double lambda = 4;
    const double mu = 4; // E ν / ((1+ν)(1−2ν)) and E / (2 (1+ν))
    double trace_a = 0;
    double trace_b = 0;
    double contraction = 0;
    for (int i = 0; i < 3; ++i)
    {
        trace_a += a[i][i];
        trace_b += b[i][i];
        for (int j = 0; j < 3; ++j)
            contraction += (a[i][j] + a[j][i]) * (b[i][j] + b[j][i]) / 4;
    }

    std::vector<double> matrix(144);
    Elasticity(e, nu).add(gradients(), kVolume, matrix);
    const LinearTetrahedron element;
    const auto nodes = element.nodes();
    const auto displacement = [&](const Tensor& t, int row) {
        double sum = 0;
        for (int d = 0; d < 3; ++d)
            sum += t[row % 3][d] * nodes[row / 3][d];
        return sum;
    };
    double work = 0;
    for (int r = 0; r < 12; ++r)
    {
        for (int c = 0; c < 12; ++c)
            work += displacement(b, r) * matrix[r * 12 + c] * displacement(a, c);
    }
    EXPECT_NEAR(work, kVolume * (lambda * trace_a * trace_b + 2 * mu * contraction), 1e-12);
}

TEST(AxialBar, ConstructorRejectsNonPositiveStiffness)
{
    EXPECT_THROW(AxialBar(0), std::invalid_argument);
    EXPECT_THROW(AxialBar(-1), std::invalid_argument);
}

TEST(AxialBar, AddMatchesWorkOfUniformStretch)
{
    // u = a x and v = b x: vᵀ K u = L EA a b. Sideways gradients do no work.
    const std::array<Vec3, 2> gradient{Vec3(-0.5, 3, 0), Vec3(0.5, -3, 0)};
    std::vector<double> matrix(4);
    AxialBar(5).add(gradient, 2.0, matrix);
    const double a = 3;
    const double b = 7;
    const double end = 2;
    EXPECT_NEAR(b * end * matrix[3] * a * end, 2 * 5 * a * b, 1e-12);
    EXPECT_EQ(matrix[1], -matrix[3]);
}

TEST(Conduction, ConstructorRejectsNonPositiveConductivity)
{
    EXPECT_THROW(Conduction(0), std::invalid_argument);
    EXPECT_THROW(Conduction(-1), std::invalid_argument);
}

TEST(Conduction, AddMatchesUniformGradients)
{
    // T = g · x and S = h · x: Sᵀ K T = V k g · h.
    const Vec3 g(1, -2, 3);
    const Vec3 h(4, 1, 5);
    std::vector<double> matrix(16);
    Conduction(2.5).add(gradients(), kVolume, matrix);
    const LinearTetrahedron element;
    const auto nodes = element.nodes();
    double sum = 0;
    for (int r = 0; r < 4; ++r)
    {
        for (int c = 0; c < 4; ++c)
            sum += h.dot(nodes[r]) * matrix[r * 4 + c] * g.dot(nodes[c]);
    }
    EXPECT_NEAR(sum, kVolume * 2.5 * g.dot(h), 1e-13);
}
