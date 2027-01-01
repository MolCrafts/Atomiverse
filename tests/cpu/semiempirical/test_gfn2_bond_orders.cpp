/// @file tests/cpu/semiempirical/test_gfn2_bond_orders.cpp
/// @brief GFN2 molecular Wiberg bond orders.

#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include "atomiverse/cpu/semiempirical/gfn2.h"

#include "cpu/semiempirical/qm_molecule_helpers.h"
#include "support/reference.h"

using namespace ATV;
using namespace ATV::cpu::semiempirical;

namespace qm = atv_test::semiempirical;

namespace
{
TEST(GFN2, LastBondOrdersMatchesFullMolecularMatrices)
{
    // tblite 0.8.0 GFN2-xTB singlepoint, neutral singlets, 0 K, accuracy 1e-4,
    // max-iter 500. Benzene, formaldehyde and distorted formaldehyde.
    // gfn2_wiberg.npy stores energy [eV], (Z, xyz [Å], q [e]) and bond-orders
    // in row order. 1.8897261245650618 Bohr/Å, 27.211386245988 eV/Eh.
    // xtb 6.8.0 --gfn 2 --wbo --acc 0.0001 --etemp 0 agrees on printed
    // entries. Its 2e-9 e wavefunction threshold sets the SCC tolerance.
    struct Reference
    {
        double energy{};
        std::vector<std::array<double, 5>> atoms;
        std::vector<double> orders;

        void read(atv_test::Reference& in) { in(energy, atoms, orders); }
    };
    GFN2 method;
    method.set_convergence(2e-9);
    method.set_max_iter(500);
    const auto cases = atv_test::Reference::load<std::vector<Reference>>("gfn2_wiberg");
    ASSERT_EQ(cases.size(), 3U);
    for (const auto& ref : cases)
    {
        SCOPED_TRACE(ref.energy);
        const auto n = ref.atoms.size();
        cpu::Frame frame(static_cast<LocalInt>(n));
        frame.box = cpu::Box::cubic(20.);
        for (std::size_t i = 0; i < n; ++i)
        {
            const auto& atom = ref.atoms[i];
            frame.span(kAtom_atomic_number)[i] = static_cast<int>(atom[0]);
            frame.span(kAtom_x)[i] = static_cast<StorageReal>(atom[1]);
            frame.span(kAtom_y)[i] = static_cast<StorageReal>(atom[2]);
            frame.span(kAtom_z)[i] = static_cast<StorageReal>(atom[3]);
        }
        method.calc_energy(frame);
        const auto orders = method.last_bond_orders();
        ASSERT_EQ(orders.size(), n * n);
        ASSERT_EQ(ref.orders.size(), orders.size());
        ASSERT_EQ(method.last_charges().size(), n);
        EXPECT_NEAR(method.last_energy(), ref.energy, 1e-4);
        for (std::size_t i = 0; i < n; ++i)
        {
            EXPECT_NEAR(method.last_charges()[i], ref.atoms[i][4], 1e-4);
            EXPECT_EQ(orders[i * n + i], 0.);
            for (std::size_t j = 0; j < n; ++j)
            {
                EXPECT_EQ(orders[i * n + j], orders[j * n + i]);
                EXPECT_NEAR(orders[i * n + j], ref.orders[i * n + j], 1e-5) << i << ", " << j;
            }
        }
    }
}

TEST(GFN2, LastBondOrdersIncludesSpinDensity)
{
    // xtb 6.8.0 --gfn 2 --wbo --uhf 2 --etemp 0 --acc 0.0001,
    // neutral O2 at 1.21 Å. The wbo file reports 2.0000000000000013.
    auto frame = qm::make_h2(1.21);
    frame.span(kAtom_atomic_number)[0] = frame.span(kAtom_atomic_number)[1] = 8;
    GFN2 method{0, 3};
    method.set_convergence(2e-9);
    method.calc_forces(frame);
    EXPECT_NEAR(method.last_bond_orders().at(1), 2., 1e-5);
}

TEST(GFN2, LastBondOrdersWeightsPartiallyOccupiedOrbitals)
{
    // H2+ has only alpha electrons. The even and odd orbitals contribute
    // opposite signs to (P S)_12 = (f_even - f_odd)/2 by symmetry.
    auto frame = qm::make_h2(2.5);
    GFN2 ion{1, 2, DftbBoundary::cluster, 0., 10000.};
    ion.calc_energy(frame);
    const auto alpha = ion.last_alpha_occupations();
    EXPECT_GT(alpha[1], 0.);
    EXPECT_EQ(ion.last_beta_occupations()[0], 0.);
    EXPECT_EQ(ion.last_beta_occupations()[1], 0.);
    EXPECT_NEAR(ion.last_bond_orders()[1], .5 * std::pow(alpha[0] - alpha[1], 2), 1e-12);
}

TEST(GFN2, LastBondOrdersClearsOnInputChangeOrFailure)
{
    GFN2 method;
    auto frame = qm::make_water();
    EXPECT_TRUE(method.last_bond_orders().empty());
    method.calc_energy(frame);
    ASSERT_EQ(method.last_bond_orders().size(), 9U);
    method.set_electric_field({0.001, 0., 0.});
    EXPECT_TRUE(method.last_bond_orders().empty());
    method.calc_energy(frame);
    ASSERT_EQ(method.last_bond_orders().size(), 9U);
    method.set_convergence(2e-9);
    EXPECT_TRUE(method.last_bond_orders().empty());
    method.calc_energy(frame);
    ASSERT_EQ(method.last_bond_orders().size(), 9U);
    frame.span(kAtom_atomic_number)[0] = 2;
    EXPECT_THROW(method.calc_energy(frame), std::runtime_error);
    EXPECT_TRUE(method.last_bond_orders().empty());
}
} // namespace
