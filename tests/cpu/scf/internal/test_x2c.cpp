/// @file tests/cpu/scf/internal/test_x2c.cpp
/// @brief Unit tests of free function `internal::x2c_hcore_gradient`
///        (cpu/scf/internal/x2c.h): dh^X2C/dR matches a central difference
///        of X2cWorkspace::hcore and is translationally invariant.
///
/// No SCF. Contracted molecular bases and a degenerate model Hamiltonian.
/// The analytic tensor follows pyscf.x2c.sfx2c1e_grad.gen_sf_hfw.

#include <algorithm>
#include <array>
#include <cmath>

#include <gtest/gtest.h>
#include <xtensor/containers/xtensor.hpp>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/basis_set.h"
#include "atomiverse/cpu/scf/internal/integral_derivatives.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/x2c.h"

using namespace ATV;

namespace
{

cpu::scf::internal::IntegralWorkspace pack_at(double z_h_ang)
{
    cpu::Frame f(2);
    f.span(kAtom_atomic_number)[0] = 1;
    f.span(kAtom_atomic_number)[1] = 1;
    f.span(kAtom_x)[0] = 0.0;
    f.span(kAtom_y)[0] = 0.0;
    f.span(kAtom_z)[0] = 0.0;
    f.span(kAtom_x)[1] = 0.0;
    f.span(kAtom_y)[1] = 0.0;
    f.span(kAtom_z)[1] = z_h_ang;
    f.box = cpu::Box::cubic(30.0);
    return cpu::scf::internal::IntegralWorkspace{f,
                                                 cpu::scf::BasisSet::STO3G,
                                                 0,
                                                 /*compute_eri=*/false,
                                                 {},
                                                 {},
                                                 /*compute_pvp=*/true};
}

/// Analytic dh^X2C/dR in the contracted basis.
xt::xtensor<double, 4> analytic_gradient(const cpu::scf::internal::IntegralWorkspace& p0)
{
    const auto view = p0.view();
    const cpu::scf::IntegralDerivPack dpack{view};
    const auto dW = cpu::scf::pvp_nuclear_deriv(view);
    return cpu::scf::internal::x2c_hcore_gradient(p0.S, p0.T, p0.V, p0.W, dpack.dS, dpack.dT, dpack.dV, dW);
}

// PySCF 2.15.1 UHF.sfx2c1e(), spin=1, point nuclei, Cartesian 6-31G*,
// approx=1e, xuncontract=False, c=137.03599967994, Å × 1.8897261245650618.
// normalized_h_0j and normalized_dh_atom1_0j are get_hcore()[0,j] and
// hcore_generator(mol)(1)[:,0,j] divided by sqrt(S[0,0] S[j,j]) for the
// first s functions on atoms 0 and 1 (Ha and Ha/bohr).
struct CorePin
{
    int element;
    int charge;
    int j;
    std::array<double, 3> x, y, z;
    double h;
    std::array<double, 3> dh;
};

constexpr CorePin pins[] = {{17,
                             0,
                             19,
                             {0, 2.27, 3.42},
                             {0, 0.41, 0.91},
                             {0, -0.19, 0.16},
                             -7.161153623192605e-05,
                             {0.00039353396219570864, 7.07776358812501e-05, -3.3398801560401754e-05}},
                            {8,
                             1,
                             15,
                             {0.05, 0.03, -0.06},
                             {0.02, 0.80, -0.72},
                             {0.11, -0.47, -0.51},
                             -1.0629480828058586,
                             {-0.048243759132995605, 1.884918078250925, -1.400812053267354}}};

cpu::scf::internal::IntegralWorkspace contracted_integrals(const CorePin& pin)
{
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(20.0);
    frame.span(kAtom_atomic_number)[0] = pin.element;
    frame.span(kAtom_atomic_number)[1] = 1;
    frame.span(kAtom_atomic_number)[2] = pin.element == 17 ? 17 : 1;
    std::ranges::copy(pin.x, frame.span(kAtom_x).begin());
    std::ranges::copy(pin.y, frame.span(kAtom_y).begin());
    std::ranges::copy(pin.z, frame.span(kAtom_z).begin());
    return {frame, cpu::scf::BasisSet::Pople631Gs, pin.charge, /*compute_eri=*/false, {}, {}, /*compute_pvp=*/true};
}

} // namespace

TEST(X2cWorkspace, HcoreMatchesContractedMolecularPins)
{
    for (const auto& pin : pins)
    {
        const auto p = contracted_integrals(pin);
        const cpu::scf::internal::X2cWorkspace workspace{p.S, p.T, p.V, p.W};
        EXPECT_NEAR(workspace.hcore()(0, pin.j) / std::sqrt(p.S(0, 0) * p.S(pin.j, pin.j)), pin.h, 1e-9);
    }
}

TEST(X2c, X2cHcoreGradientMatchesContractedMolecularPins)
{
    for (const auto& pin : pins)
    {
        const auto p = contracted_integrals(pin);
        const auto dh = analytic_gradient(p);
        for (std::size_t axis = 0; axis < 3; ++axis)
            EXPECT_NEAR(dh(1, axis, 0, pin.j) / std::sqrt(p.S(0, 0) * p.S(pin.j, pin.j)), pin.dh[axis], 1e-9);
    }
}

TEST(X2c, X2cHcoreGradientMatchesCentralDifferenceOnH2)
{
    constexpr double z0 = 0.74;
    constexpr double delta_bohr = 1e-5;
    const double delta_ang = delta_bohr * units::kBohrInAngstrom;

    const auto p0 = pack_at(z0);
    ASSERT_GT(p0.W.size(), 0u);
    const auto dh = analytic_gradient(p0);

    const auto pp = pack_at(z0 + delta_ang);
    const auto pm = pack_at(z0 - delta_ang);
    const cpu::scf::internal::X2cWorkspace wp{cpu::scf::RealMatrix(pp.S), cpu::scf::RealMatrix(pp.T),
                                              cpu::scf::RealMatrix(pp.V), cpu::scf::RealMatrix(pp.W)};
    const cpu::scf::internal::X2cWorkspace wm{cpu::scf::RealMatrix(pm.S), cpu::scf::RealMatrix(pm.T),
                                              cpu::scf::RealMatrix(pm.V), cpu::scf::RealMatrix(pm.W)};

    const int n = p0.n_basis;
    ASSERT_EQ(static_cast<int>(dh.shape(0)), 2);
    ASSERT_EQ(static_cast<int>(dh.shape(2)), n);
    double max_err = 0.0;
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const double fd = (wp.hcore()(i, j) - wm.hcore()(i, j)) / (2.0 * delta_bohr);
            const double err = std::abs(fd - dh(1, 2, i, j));
            max_err = std::max(err, max_err);
        }
    }
    EXPECT_LT(max_err, 5e-6) << "max |analytic − FD| on dh^X2C/dZ_H";
}

// Translational invariance of the core operator along z: the two atomic
// z-derivatives cancel element-wise.
TEST(X2c, X2cHcoreGradientIsTranslationallyInvariant)
{
    const auto p0 = pack_at(0.74);
    ASSERT_GT(p0.W.size(), 0u);
    const auto dh = analytic_gradient(p0);
    const int n = p0.n_basis;
    ASSERT_EQ(static_cast<int>(dh.shape(0)), 2);
    ASSERT_EQ(static_cast<int>(dh.shape(2)), n);
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            const double net = dh(0, 2, i, j) + dh(1, 2, i, j);
            EXPECT_LT(std::abs(net), 1e-8) << "i=" << i << " j=" << j;
        }
    }
}

// With S=T=I and V=W=0 the two electronic levels are degenerate.
// Each solves E(E+2c²)=2c². A symmetric perturbation of V acts
// within this doublet with weight equal to the large-component norm.
TEST(X2c, X2cHcoreGradientPreservesDegenerateDoubletResponse)
{
    constexpr double c = 2.0;
    const xt::xtensor<double, 2> identity = {{1., 0.}, {0., 1.}};
    const xt::xtensor<double, 2> zero = xt::zeros<double>({2, 2});
    const xt::xtensor<double, 4> fixed = xt::zeros<double>({1, 3, 2, 2});
    auto dv = fixed;
    dv(0, 1, 0, 1) = dv(0, 1, 1, 0) = 1.;
    const auto dh = cpu::scf::internal::x2c_hcore_gradient(identity, identity, zero, zero, fixed, fixed, dv, fixed, c);
    const double e = c * c * (std::sqrt(1. + 2. / (c * c)) - 1.);
    const double weight = 1. / (1. + e * e / (2. * c * c));
    EXPECT_NEAR(dh(0, 1, 0, 1), weight, 1e-12);
    EXPECT_NEAR(dh(0, 1, 1, 0), weight, 1e-12);
    EXPECT_NEAR(dh(0, 1, 0, 0), 0., 1e-12);
}
