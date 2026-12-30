/// @file tests/cpu/gpw/test_gpw_parameters.cpp
/// @brief Unit tests of `cpu::gpw::GpwParameters` (cpu/gpw/gpw_parameters.h)
///        through `cpu::gpw::GpwDft`: defaults, derived values and the values
///        every setter refuses. No SCF.

#include "atomiverse/cpu/gpw/gpw_parameters.h"

#include <array>
#include <limits>
#include <stdexcept>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/gpw/gpw.h"

using namespace ATV::cpu::gpw;
using ATV::cpu::xc::XCType;
using ATV::electronic::KPointList;
using ATV::electronic::MonkhorstPack;
using ATV::electronic::Smearing;

namespace
{

constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
constexpr double kInf = std::numeric_limits<double>::infinity();

GpwDft method() { return {{}, 100.0, XCType::PBE}; }

} // namespace

TEST(GpwParameters, ConstructorRejectsInvalidCutoffs)
{
    for (const double cutoff : {0.0, -1.0, kNan, kInf})
        EXPECT_THROW((GpwDft{{}, cutoff, XCType::PADE}), std::invalid_argument) << cutoff;
    EXPECT_THROW((GpwDft{{}, 100.0, XCType::PADE, {30.0, 40.0}}), std::invalid_argument);
    EXPECT_THROW((GpwDft{{}, 100.0, XCType::PADE, {100.0}}), std::invalid_argument);
    EXPECT_EQ((GpwDft{{}, 100.0, XCType::PADE, {40.0, 10.0}}.ngrids()), 3);
}

TEST(GpwParameters, ConstructorRejectsUnsupportedFunctional)
{
    EXPECT_THROW((GpwDft{{}, 100.0, XCType::PBE0}), std::invalid_argument);
}

TEST(GpwParameters, SetConvergenceDerivesResidualFromTol)
{
    auto m = method();
    EXPECT_DOUBLE_EQ(m.tol(), 1e-8);
    EXPECT_DOUBLE_EQ(m.residual_tol(), 1e-5);
    m.set_convergence(1e-10);
    EXPECT_DOUBLE_EQ(m.residual_tol(), 1e-7);
    // A loose energy threshold does not loosen the forces.
    m.set_convergence(1e-4);
    EXPECT_DOUBLE_EQ(m.residual_tol(), 1e-5);
    m.set_convergence(1e-9, 1e-3);
    EXPECT_DOUBLE_EQ(m.residual_tol(), 1e-3);
    for (const double invalid : {0.0, -1.0, kNan, kInf})
    {
        EXPECT_THROW(m.set_convergence(invalid), std::invalid_argument) << invalid;
        EXPECT_THROW(m.set_convergence(1e-8, invalid), std::invalid_argument) << invalid;
    }
    EXPECT_DOUBLE_EQ(m.tol(), 1e-9);
    EXPECT_DOUBLE_EQ(m.residual_tol(), 1e-3);
}

TEST(GpwParameters, ScfSettersRejectValuesOutsideTheirRange)
{
    auto m = method();
    EXPECT_NO_THROW(m.set_max_iter(0));
    EXPECT_THROW(m.set_max_iter(-1), std::invalid_argument);
    EXPECT_NO_THROW(m.set_diis(0));
    EXPECT_THROW(m.set_diis(-1), std::invalid_argument);
    EXPECT_NO_THROW(m.set_mixing(1.0));
    for (const double fraction : {0.0, 1.5, kNan})
        EXPECT_THROW(m.set_mixing(fraction), std::invalid_argument) << fraction;
    EXPECT_THROW(m.set_level_shift(-0.1), std::invalid_argument);
    EXPECT_THROW(m.set_level_shift(kNan), std::invalid_argument);
}

TEST(GpwParameters, SetChargeRetainsSignedCellCharge)
{
    auto m = method();
    EXPECT_EQ(m.charge(), 0);
    for (int charge : {1, -1, 0})
    {
        m.set_charge(charge);
        EXPECT_EQ(m.charge(), charge);
        EXPECT_FALSE(m.is_uks());
    }
}

TEST(GpwParameters, SetSpinSelectsUks)
{
    auto m = method();
    EXPECT_FALSE(m.is_uks());
    EXPECT_THROW(m.set_spin(0, 0), std::invalid_argument);
    EXPECT_THROW(m.set_spin(-1, 2), std::invalid_argument);
    EXPECT_THROW(m.set_spin(std::numeric_limits<int>::max(), 1), std::invalid_argument);
    EXPECT_THROW(m.set_spin(1, 1, {kNan}), std::invalid_argument);
    EXPECT_FALSE(m.is_uks());
    m.set_spin(7, 5);
    EXPECT_TRUE(m.is_uks());
    EXPECT_EQ(m.n_alpha(), 7);
    EXPECT_EQ(m.n_beta(), 5);
}

TEST(GpwParameters, SetSmearingRejectsUnsupportedKindAndWidth)
{
    auto m = method();
    EXPECT_THROW(m.set_smearing(Smearing::gaussian), std::invalid_argument);
    EXPECT_THROW(m.set_smearing(Smearing::fermi_dirac, 0.0), std::invalid_argument);
    EXPECT_THROW(m.set_smearing(Smearing::fermi_dirac, kNan), std::invalid_argument);
    EXPECT_THROW(m.set_smearing(Smearing::methfessel_paxton, 0.02, 0), std::invalid_argument);
    EXPECT_EQ(m.smearing(), Smearing::none);
    m.set_smearing(Smearing::methfessel_paxton, 0.03, 2);
    EXPECT_DOUBLE_EQ(m.degauss(), 0.03);
    EXPECT_EQ(m.mp_order(), 2);
}

TEST(GpwParameters, UsesKpathForEveryCaseWithBlochOrbitals)
{
    auto m = method();
    EXPECT_FALSE(m.uses_kpath());
    m.set_k_points(MonkhorstPack{{1, 1, 1}, false, true, std::array{0, 0, 1}});
    EXPECT_TRUE(m.uses_kpath());
    m.set_k_points(MonkhorstPack{{1, 1, 1}, false, true, std::array{0, 0, 0}});
    EXPECT_FALSE(m.uses_kpath());
    m.set_k_points(MonkhorstPack{{1, 2, 1}});
    EXPECT_TRUE(m.uses_kpath());
    m.set_k_points(KPointList{{{0.0, 0.0, 0.0}}, {1.0}});
    EXPECT_TRUE(m.uses_kpath());
    m.set_k_points(MonkhorstPack{});
    EXPECT_FALSE(m.uses_kpath());
    m.set_smearing(Smearing::fermi_dirac);
    EXPECT_TRUE(m.uses_kpath());
}

TEST(GpwParameters, SetKPointsRejectsInvalidSampling)
{
    auto m = method();
    EXPECT_THROW(m.set_k_points(MonkhorstPack{{2, 0, 2}}), std::invalid_argument);
    EXPECT_THROW(m.set_k_points(KPointList{}), std::invalid_argument);
    EXPECT_THROW(m.set_k_points(KPointList{{{0.0, 0.0, 0.0}}, {}}), std::invalid_argument);
    EXPECT_THROW(m.set_k_points(KPointList{{{kNan, 0.0, 0.0}}, {1.0}}), std::invalid_argument);
    EXPECT_THROW(m.set_k_points(KPointList{{{0.0, 0.0, 0.0}}, {0.0}}), std::invalid_argument);
    EXPECT_FALSE(m.uses_kpath());
}

TEST(GpwParameters, SetDispersionReplacesTheModel)
{
    auto m = method();
    EXPECT_TRUE(std::holds_alternative<std::monostate>(m.dispersion()));
    m.set_dispersion(ATV::gpw::D3{});
    m.set_dispersion(ATV::gpw::D4{});
    EXPECT_TRUE(std::holds_alternative<ATV::gpw::D4>(m.dispersion()));
    EXPECT_THROW(m.set_dispersion(ATV::pw::D2{0.75, -1, {}}), std::invalid_argument);
    EXPECT_THROW(m.set_dispersion(ATV::gpw::D3{.cutoff_bohr = 0.0}), std::invalid_argument);
    EXPECT_THROW(m.set_dispersion(ATV::gpw::MBD{.k_mesh = std::array{1, 0, 1}}), std::invalid_argument);
    EXPECT_TRUE(std::holds_alternative<ATV::gpw::D4>(m.dispersion()));
}

TEST(GpwParameters, SetPlusURejectsConflictingShells)
{
    auto m = method();
    const PlusU net{molrs::Element::Ni, 2, 4.0, PlusUProjector::NetMulliken};
    const PlusU gross{molrs::Element::O, 1, 1.0};
    EXPECT_THROW(m.set_plus_u({net, net}), std::invalid_argument);
    EXPECT_THROW(m.set_plus_u({net, gross}), std::invalid_argument);
    EXPECT_THROW(m.set_plus_u({{molrs::Element::Ni, 2, kNan}}), std::invalid_argument);
    EXPECT_THROW(m.set_plus_u({{molrs::Element::Ni, -1, 1.0}}), std::invalid_argument);
    EXPECT_TRUE(m.plus_u().empty());
}

TEST(GpwParameters, SetGridRejectsInvalidLevels)
{
    auto m = method();
    // A nonpositive relative cutoff selects the coarsest grid.
    for (const double cutoff : {0.0, -1.0})
        EXPECT_NO_THROW(m.set_grid(2, cutoff)) << cutoff;
    for (const double cutoff : {kNan, kInf})
        EXPECT_THROW(m.set_grid(2, cutoff), std::invalid_argument) << cutoff;
    EXPECT_THROW(m.set_grid(0), std::invalid_argument);
    EXPECT_THROW(m.set_grid(2, 40.0, 1.0), std::invalid_argument);
    GpwDft explicit_grids{{}, 100.0, XCType::PADE, {40.0}};
    EXPECT_THROW(explicit_grids.set_grid(3), std::invalid_argument);
    EXPECT_THROW(explicit_grids.set_grid(2, 40.0, 3.0, true), std::invalid_argument);
    EXPECT_NO_THROW(explicit_grids.set_grid(2, 30.0));
}

TEST(GpwParameters, SetNonperiodicRejectsWrappingInPeriodicCell)
{
    auto m = method();
    EXPECT_THROW(m.set_nonperiodic(false, true), std::invalid_argument);
    EXPECT_NO_THROW(m.set_nonperiodic(true, true));
}

TEST(GpwParameters, ThresholdSettersRejectValuesOutsideTheirRange)
{
    auto m = method();
    for (const double eps : {0.0, 1.0, kNan})
        EXPECT_THROW(m.set_eps_default(eps), std::invalid_argument) << eps;
    for (const double threshold : {-1e-8, kNan, kInf})
        EXPECT_THROW(m.set_lindep_threshold(threshold), std::invalid_argument) << threshold;
    for (const double step : {0.0, -1.0, 0.1, 0.2, kInf, -kInf, kNan})
        EXPECT_THROW(m.set_stress_strain(step), std::invalid_argument) << step;
    EXPECT_THROW(m.set_stress_axes({false, false, false}), std::invalid_argument);
    EXPECT_DOUBLE_EQ(m.stress_strain_h(), 2e-3);
}

TEST(Kind, ConstructorRejectsInconsistentBasisDimensions)
{
    constexpr auto h = molrs::Element::H;
    GaussianBasis basis(h, "DZV-GTH-PADE");
    const GthPotential pot(h, "GTH-PBE-q1");
    auto& set = basis.sets.front();
    set.ncoef = 1;
    EXPECT_THROW((Kind{h, basis, pot}), std::invalid_argument);
    set.ncoef = 2;
    set.coef.pop_back();
    EXPECT_THROW((Kind{h, basis, pot}), std::invalid_argument);
    set.lmax = 1;
    set.nshell = {std::numeric_limits<int>::max(), 1};
    EXPECT_THROW((Kind{h, basis, pot}), std::invalid_argument);
}

TEST(GpwParameters, ConstructorRechecksChangedKindBeforeTakingOwnership)
{
    constexpr auto h = molrs::Element::H;
    Kind kind(h, GaussianBasis(h, "DZV-GTH-PADE"), GthPotential(h, "GTH-PBE-q1"));
    kind.pot.channels = {{0, 0.35, 2, {0.2, 0.025, 0.025}}};
    EXPECT_THROW((GpwDft{{kind}, 400, XCType::PBE}), std::invalid_argument);
    kind.pot.channels.front().nproj = std::numeric_limits<int>::max();
    EXPECT_THROW((GpwDft{{kind}, 400, XCType::PBE}), std::invalid_argument);
    kind.pot.channels.clear();
    kind.basis.sets.front().exps.clear();
    EXPECT_THROW((GpwDft{{kind}, 400, XCType::PBE}), std::invalid_argument);
}
