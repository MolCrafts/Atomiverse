/// @file
/// @brief Independent strain derivatives for the periodic Gaussian grid.
#include "atomiverse/cpu/scf/internal/kpoint_hf_stress.h"
#include <cmath>
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf::internal;

// PySCF 2.15.1 Cell.ewald and tools.pbc.madelung, precision 1e-8,
// H2 STO-3G, shifted 2x1x1. Symmetric strains at 0.001 and 0.0005,
// Richardson extrapolation of central differences in Ha.
Mat3 tilted_cell()
{
    Mat3 h{};
    h(0, 0) = 4.;
    h(0, 1) = .252;
    h(0, 2) = -.164;
    h(1, 1) = 4.08;
    h(1, 2) = .208;
    h(2, 2) = 4.16;
    return h;
}

TEST(KpointHfStress, EwaldNuclearDifferentiatesTheIons)
{
    const auto h = tilted_cell();
    const double z[] = {1, 1};
    double r[][3] = {{.13, .28, .31}, {.42, .51, 1.66}};
    for (auto& atom : r)
    {
        const auto v = h * Vec3{atom[0], atom[1], atom[2]} / 4.;
        for (int i = 0; i < 3; ++i)
            atom[i] = v[i];
    }
    Strain result{};
    ewald_nuclear(z, r, 2, cpu::Box(h), 1e-8, {}, &result);
    constexpr Strain expected{.4318897016969599,    .4550066848665694,  -.250123622868655,
                              -.027712573800816227, -.0696565942416294, -.11573189916920985};
    for (size_t d = 0; d < 6; ++d)
        EXPECT_NEAR(result[d], expected[d], 1e-7);
}

TEST(KpointHfStress, EwaldNuclearDifferentiatesTheProbeAndBackground)
{
    auto h = tilted_cell();
    h(0, 0) *= 2;
    const double z = 1;
    const double r[1][3]{};
    Strain result{};
    ewald_nuclear(&z, r, 1, cpu::Box(h), 1e-8, {}, &result);
    constexpr Strain expected{-.4878799317785676, .022278676003795184,  .011032814406786162,
                              .03153918927541651, -.021097065453427415, .004363437214882637};
    for (size_t d = 0; d < 6; ++d)
        EXPECT_NEAR(-2 * result[d], expected[d], 1e-7);
}

TEST(KpointHfStress, WrappedWavevectorUsesReciprocalLatticeEdges)
{
    const cpu::Box box(tilted_cell());
    const auto b = box.recip_cell();
    const auto v = b * Vec3{2, 1, -2};
    const double g[] = {v[0], v[1], v[2]};
    const int mesh[] = {5, 5, 5};
    // Reduced Q=(2.75,1,-2.5) wraps only along a*. The shear
    // derivative of 4 pi / Q² is 8 pi Qx Qy / Q⁴.
    const auto q = wrapped_wavevector(box.cell(), b, mesh, g, b * Vec3{.75, 0, -.5});
    const auto expected = b * Vec3{-2.25, 1, -2.5};
    for (int i = 0; i < 3; ++i)
        EXPECT_NEAR(q[i], expected[i], 1e-13);
    Strain result{};
    add_dyad(result, q, 8 * std::numbers::pi / std::pow(q.norm_squared(), 2));
    EXPECT_NEAR(result[3], 8 * std::numbers::pi * expected[0] * expected[1] / std::pow(expected.norm_squared(), 2),
                1e-13);
}

TEST(KpointHfStress, CollocateDifferentiatesCartesianPolynomialAndExponent)
{
    // p_y(u)=u_y exp(-|u|²/2), u=(1,2,3), unit real adjoint at grid origin.
    const double alpha = .5;
    const double coeff = 1.;
    const cpu::scf::native::Shell sh{1, &alpha, &coeff, {-1, -2, -3}, 1, 1};
    const std::array<double, 3> zero{};
    GridPanel ao;
    GridPanel adjoint{1.};
    const auto moments =
        collocate({&sh, 1}, {&zero, 1}, cpu::Box::cubic(10.), {1, 1, 1}, zero, {&zero, 1}, ao, nullptr, {&adjoint, 1});
    constexpr Strain expected{-2, -6, -18, -3.5, -6, -10.5};
    for (size_t d = 0; d < 6; ++d)
        EXPECT_NEAR(moments[d], std::exp(-7.) * expected[d], 1e-14);
}

// At image T=(4,0,0), k=(±π/8,0,0) gives phases ±i. The real
// contraction of adjoints (3+2i, 1-i) is 3. The displacement is
// (-1,0,0), so only the xx derivative of exp(-r²/2) survives.
TEST(KpointHfStress, CollocateSumsComplexBlochWeights)
{
    const double alpha = .5;
    const double coeff = 1.;
    const cpu::scf::native::Shell sh{1, &alpha, &coeff, {-3, 0, 0}, 0, 0};
    const std::array<double, 3> zero{};
    const std::array<double, 3> image{4, 0, 0};
    const std::array<double, 3> kpts[] = {{std::numbers::pi / 8, 0, 0}, {-std::numbers::pi / 8, 0, 0}};
    const GridPanel adjoints[] = {{{3., 2.}}, {{1., -1.}}};
    GridPanel ao;
    const auto moments =
        collocate({&sh, 1}, {&image, 1}, cpu::Box::cubic(4.), {1, 1, 1}, zero, kpts, ao, nullptr, adjoints);
    EXPECT_NEAR(moments[0], -3 * std::exp(-.5), 1e-14);
    for (size_t d = 1; d < moments.size(); ++d)
        EXPECT_EQ(moments[d], 0.);
}
} // namespace
