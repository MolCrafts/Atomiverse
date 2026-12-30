/// @file Tests of bare exchange products and the indefinite projected spectrum.
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/internal/exact_jk.h"
#include "atomiverse/cpu/scf/internal/integrals.h"
#include "atomiverse/cpu/scf/internal/spin_flip_response.h"
#include "atomiverse/cpu/scf/slater_determinant.h"
#include "atomiverse/cpu/scf/spin_analysis.h"
#include "atomiverse/cpu/scf/tdhf.h"
#include "support/reference.h"
#include <array>
#include <gtest/gtest.h>
#include <numeric>
#include <xtensor/containers/xadapt.hpp>

using namespace ATV;
using namespace ATV::cpu::scf;

namespace
{
// PySCF 2.15.1 int2e, Cartesian STO-3G, NORMALIZE_GTO=False,
// H2 at 0.74 * 1.8897261245650618 Bohr. Entries (00|00), (00|11),
// (01|01), (00|01) in Ha. The AO pair order is 01, 00, 10.
constexpr double self = 0.7746059298062673;
constexpr double direct = 0.56999487185769826;
constexpr double exchange = 0.29759054552702718;
constexpr double mixed = 0.4445911156324999;

const RealMatrix o = {{1.}, {0.}};
const RealMatrix v = {{0., 1.}, {1., 0.}};
const RealMatrix s = {{0.}, {1.}};
const RealVector gaps = {1., 2., 3.};
cpu::Frame hydrogen()
{
    cpu::Frame frame{2};
    for (int i = 0; i < 2; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        frame.span(kAtom_x)[i] = 0.;
        frame.span(kAtom_y)[i] = 0.;
        frame.span(kAtom_z)[i] = .74 * i;
    }
    frame.box = cpu::Box::cubic(20.);
    return frame;
}
} // namespace

TEST(SpinFlipResponse, ApplyKeepsNonsymmetricExchangeAndRectangularCoupling)
{
    const auto frame = hydrogen();
    const internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    const RealMatrix trials = {{0., 1., -1.}, {0., 2., 0.}, {0., -3., 2.}};
    for (double mb : {0., 4000.})
    {
        internal::ExactJK jk;
        jk.prepare(ints.view(), mb);
        ASSERT_EQ(jk.cached(), mb > 0.);
        const internal::SpinFlipResponse action(jk, {o, v}, {o, s}, gaps);
        RealMatrix result = xt::ones<double>({3, 3});
        action.apply(trials, result, 1, 3);
        EXPECT_EQ(result(0, 0), 1.);
        EXPECT_NEAR(result(0, 1), 1. - direct - 2. * mixed + 3. * exchange, 1e-12);
        EXPECT_NEAR(result(1, 1), 2. * (2. - self) + 2. * mixed, 1e-12);
        EXPECT_NEAR(result(2, 1), -exchange - 2. * mixed - 3. * (3. - direct), 1e-12);
        EXPECT_NEAR(result(0, 2), direct - 1. - 2. * exchange, 1e-12);
        EXPECT_NEAR(result(1, 2), -mixed, 1e-12);
        EXPECT_NEAR(result(2, 2), exchange + 2. * (3. - direct), 1e-12);
    }
}

TEST(SpinFlipResponse, DiagonalUsesCoulombIntegralsOfBothSectors)
{
    const auto frame = hydrogen();
    const internal::IntegralWorkspace ints(frame, BasisSet::STO3G);
    internal::ExactJK jk;
    jk.prepare(ints.view());
    const internal::SpinFlipResponse action(jk, {o, v}, {o, s}, gaps);
    const auto diag = action.diagonal();
    EXPECT_NEAR(diag(0), 1. - direct, 1e-12);
    EXPECT_NEAR(diag(1), 2. - self, 1e-12);
    EXPECT_NEAR(diag(2), 3. - direct, 1e-12);
}

TEST(SpinFlipResponse, SmallIncludesBothDenseCrossovers)
{
    EXPECT_TRUE(internal::SpinFlipResponse::small(512, true));
    EXPECT_FALSE(internal::SpinFlipResponse::small(513, true));
    EXPECT_TRUE(internal::SpinFlipResponse::small(256, false));
    EXPECT_FALSE(internal::SpinFlipResponse::small(257, false));
}

TEST(SpinFlipModes, ConstructorRejectsComplexZeroAndNegativeMetricPoles)
{
    // The final JH block [[2,1],[-1,2]] has eigenvalues 2 ± i.
    RealMatrix h = xt::zeros<double>({8, 8});
    const std::array signs = {1, 1, -1, 1, 1, 1, 1, -1};
    h(0, 0) = 3.;
    h(1, 1) = 1e-8;
    h(2, 2) = -.25;
    h(3, 3) = h(4, 4) = .5;
    h(5, 5) = -1.;
    h(6, 6) = 2.;
    h(7, 7) = -2.;
    h(6, 7) = h(7, 6) = 1.;
    const internal::SpinFlipModes modes(h, signs);
    ASSERT_EQ(modes.physical.size(), 3u);
    EXPECT_DOUBLE_EQ(modes.real(modes.physical[0]), .5);
    EXPECT_DOUBLE_EQ(modes.real(modes.physical[1]), .5);
    EXPECT_DOUBLE_EQ(modes.real(modes.physical[2]), 3.);
}

namespace
{
// PySCF 2.15.1, neutral triplet O2·(H2O)2, Cartesian 6-31G, no symmetry or RI.
// Angstrom coordinates times 1.8897261245650618 Bohr/Å. UHF MINAO, full ERIs,
// conv_tol=1e-11, conv_tol_grad=1e-10, CDIIS errors scaled by 1e5.
// NORMALIZE_GTO=False keeps the tabulated 6-31G contraction scale used by the AO integrals.
// sf_uhf.npy stores mo_coeff (column major), mo_energy and mo_occ per spin.
void check_low_roots(bool tda, const std::array<double, 5>& expected)
{
    constexpr double xyz[][3] = {
        {0, 0, 0},      {0, 0, 1.2075},        {3.2, .2, .3},        {3.2, .9572, .8865}, {3.2, -.5572, .8865},
        {-3.1, .4, .8}, {-3.1, 1.1572, .2135}, {-3.1, -.3572, .2135}};
    constexpr std::array numbers{8, 8, 8, 1, 1, 8, 1, 1};
    cpu::Frame frame(numbers.size());
    frame.box = cpu::Box::cubic(20.);
    for (std::size_t i = 0; i < numbers.size(); ++i)
    {
        frame.span(kAtom_atomic_number)[i] = numbers[i];
        frame.span(kAtom_x)[i] = xyz[i][0];
        frame.span(kAtom_y)[i] = xyz[i][1];
        frame.span(kAtom_z)[i] = xyz[i][2];
    }
    const internal::IntegralWorkspace ints(frame, BasisSet::Pople631G);
    RealMatrix ca;
    RealMatrix cb;
    std::vector<double> ea;
    std::vector<double> eb;
    std::vector<double> fa;
    std::vector<double> fb;
    atv_test::Reference pin("sf_uhf");
    pin(ca, ea, fa, cb, eb, fb);
    const SlaterDeterminant det(ca, xt::adapt(ea), xt::adapt(fa), 19, cb, xt::adapt(eb), xt::adapt(fb), 17);
    det.validate(ints.S);
    ASSERT_EQ(19 * (ints.n_basis - 17), 513);
    // UHF e_tot = V_nn + (Tr[P Hcore] + sum of occupied orbital energies)/2 and spin_square()[0].
    const double occupied = std::inner_product(ea.begin(), ea.end(), fa.begin(), 0.) +
                            std::inner_product(eb.begin(), eb.end(), fb.begin(), 0.);
    ASSERT_NEAR(ints.V_nuc + .5 * (det.expect(ints.Hcore) + occupied), -301.5147454809419, 1e-7);
    ASSERT_NEAR(2. + compute_spin_contamination(ca, cb, ints.S, 19, 17), 2.034177516285247, 1e-7);

    internal::ExactJK jk;
    jk.prepare(ints.view(), 4000., false, 0., 1e-15);
    const auto result = internal::SpinFlipResponse::solve(det, jk, 4000., static_cast<int>(expected.size()), tda);
    ASSERT_EQ(result.energy_ev.size(), expected.size());
    ASSERT_EQ(result.residual_norm_ha.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); ++i)
    {
        EXPECT_NEAR(result.energy_ev[i], expected[i], 1e-5) << i;
        EXPECT_GE(result.residual_norm_ha[i], 0.);
        EXPECT_LT(result.residual_norm_ha[i], 1e-9) << i;
        EXPECT_EQ(result.oscillator_strength.at(i), 0.);
        for (int axis = 0; axis < 3; ++axis)
            EXPECT_EQ(result.transition_dipole_au.at(i, axis), 0.);
    }
}
} // namespace

// PySCF 2.15.1 s8 int2e, ao2mo.incore.general(compact=False). A = gap - (ij|ab)
// in each direction, C = -(ib|aj). Lowest eigh(A_F) roots, 27.211386245988 eV/Ha.
TEST(SpinFlipResponse, SolveTdaBeyondDenseCrossover)
{
    check_low_roots(true, {0.45754620196, 1.96849970179, 1.97011603685, 3.35472744236, 7.83774631314});
}

// Same orbitals and integrals. Lowest positive-norm eig([[A_F,C],[-C.T,-A_R]])
// poles with Re > 1e-8 Ha and |Im| <= 1e-9 Ha.
TEST(SpinFlipResponse, SolveTdhfBeyondDenseCrossover)
{
    check_low_roots(false, {1.74360206795, 1.74516194130, 3.21142353639, 6.89950741163, 6.93734649637});
}
