/// @file tests/cpu/semiempirical/test_td_dftb3.cpp
/// @brief Atomic spin response on a restricted 3ob reference.

#include <array>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/core/units.h"
#include "atomiverse/cpu/semiempirical/dftb3.h"
#include "atomiverse/cpu/semiempirical/internal/dftb3_density.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;
namespace qm = atv_test::semiempirical;

TEST(DFTB3, TdCasidaUsesSuppliedAtomicSpinOnlyForTriplets)
{
    const auto frame = qm::make_h2();
    DFTB3 method(DftbSkSet::ThreeOb);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_max_iter(1); // Homonuclear H2 already has stationary neutral charges.
    constexpr auto triplet = TdDftbChannel::triplet;
    EXPECT_THROW((void)method.td_casida(frame, 1, 0, 0, triplet), std::invalid_argument);
    const auto singlet = method.td_casida(frame, 1);
    method.set_spin(basis_data::kDftbSpinConstantsLdaHa);
    const auto t = method.td_casida(frame, 1, 1, 1, triplet);
    ASSERT_EQ(t.channel, triplet);
    // The two equal and opposite transition charges give K = 2 W_ss q^2.
    const double gap = t.ks_gap_ev.at(0);
    const double q = t.transition_charge.at(0);
    const double w = -.064 * units::kHartreeInEv;
    EXPECT_NEAR(t.casida_ev2.at(0), gap * (gap + 8 * w * q * q), 1e-12);
    EXPECT_EQ(method.td_casida(frame, 1).energy_ev, singlet.energy_ev);
}

TEST(DFTB3, TdCasidaRejectsFractionalTripletReference)
{
    cpu::Frame carbon(1);
    carbon.span(kAtom_atomic_number)[0] = 6;
    carbon.box = cpu::Box::cubic(20.);
    DFTB3 method(DftbSkSet::ThreeOb);
    method.set_hubbard_derivatives(basis_data::k3obHubbardDerivsHa);
    method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
    method.set_max_iter(1);
    qm::expect_throw_has<std::runtime_error>([&] { (void)method.td_casida(carbon, 1, 0, 0, TdDftbChannel::triplet); },
                                             {"non-positive orbital gap"});
}

// DFTB+ 26.1, 3ob-3-1 H(s), C/O(sp), neutral at 0 K, geometries in angstrom.
// ThirdOrderFull, DampXH 4, SCCTolerance 1e-12 e. Use minus gross_atomic_charges
// from results.tag for one density update. Triplet W(H,C,O) = -.072, -.023,
// -.028 Ha. ThirdOrderFull excludes Casida in 26.1. At the converged charges,
// take the diagonal of WriteHS(DFTB3) - WriteHS(DFTB2), with damping only
// in DFTB3. For each atom place a point charge 0.13 bohr above it in z.
// Solve for the charges giving those electron shifts at the nuclei in the
// second-order Casida run (Stratmann, no TDA). All orbital energies
// agree with ThirdOrderFull within 2e-14 Ha. The spin kernel is unchanged.
// Roots in eV are sqrt(exc_energies_sqr) * 27.211386245988.
TEST(Dftb3Density, SolveCasidaMatchesMolecularTriplets)
{
    const auto check = [](const std::vector<int>& numbers, const std::vector<std::array<double, 3>>& xyz,
                          const std::vector<double>& excess, std::array<double, 3> expected) {
        cpu::Frame frame(static_cast<int>(numbers.size()));
        frame.box = cpu::Box::cubic(20.);
        for (int i = 0; i < frame.nlocal(); ++i)
        {
            frame.span(kAtom_atomic_number)[i] = numbers[i];
            frame.span(kAtom_x)[i] = xyz[i][0];
            frame.span(kAtom_y)[i] = xyz[i][1];
            frame.span(kAtom_z)[i] = xyz[i][2];
        }
        DFTB3 method(DftbSkSet::ThreeOb);
        method.set_spin(basis_data::kDftbSpinConstantsPbeHa);
        cpu::semiempirical::internal::Dftb3Density density(frame, method, false);
        TdDftbResult result;
        result.channel = TdDftbChannel::triplet;
        density.prepare_casida(result, 3, 0, 0);
        density.prepare_geometry(frame, method, basis_data::k3obHubbardDerivsHa);
        density.shift(excess);
        density.diagonalize();
        density.solve_casida(result, 3, frame, excess, method);
        ASSERT_EQ(result.energy_ev.size(), expected.size());
        ASSERT_EQ(result.oscillator_strength.size(), expected.size());
        for (std::size_t i = 0; i < expected.size(); ++i)
        {
            EXPECT_NEAR(result.energy_ev[i], expected[i], 1e-4);
            EXPECT_NEAR(result.oscillator_strength[i], 0., 1e-12);
        }
    };
    check({8, 1, 1}, {{0., 0., 0.}, {.98, .02, -.03}, {-.26, .96, .12}},
          {.703461959231, -.3535540364753, -.3499079227557}, {16.7656137029598, 17.8338027069859, 18.9089503325529});
    check({6, 8, 1, 1}, {{0., 0., 0.}, {1.21, 0., 0.}, {-.58, .94, 0.}, {-.61, -.92, .04}},
          {-.292230998201, .3404916500031, -.022702925759, -.025557726043},
          {4.3247246676814, 6.8171625990764, 8.1809662114513});
}
