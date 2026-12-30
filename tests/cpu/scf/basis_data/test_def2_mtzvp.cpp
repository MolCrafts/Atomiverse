/// @file tests/cpu/scf/basis_data/test_def2_mtzvp.cpp
/// @brief Raw def2-mTZVP contractions, core requirements and AO dimensions.
#include <array>
#include <gtest/gtest.h>
#include <stdexcept>
#include <utility>
#include <vector>

#include "atomiverse/cpu/scf/ecp_potential.h"
#include "atomiverse/cpu/scf/internal/basis_lookup.h"
#include "atomiverse/cpu/scf/internal/ecp_integrals.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

namespace
{
using namespace ATV;
using namespace ATV::cpu::scf;
constexpr auto kBasis = BasisSet::Def2mTZVP;

// Basis Set Exchange def2-mTZVP v1 (S. Ehlert), paired with def2-ECP
// and Stuttgart RSC 1997. Lu lacks a matching 28-electron core.
TEST(Def2mTZVP, BasisTableCoversOnlyPairedRows)
{
    const auto& table = internal::basis_table(kBasis);
    const auto& cores = EcpPotential::family_table(internal::default_orbital_ecp(kBasis));
    ASSERT_EQ(table.size(), 104U);
    ASSERT_EQ(cores.size(), table.size());
    for (int z = 0; z <= 103; ++z)
    {
        SCOPED_TRACE(z);
        const bool supported = (z >= 1 && z <= 70) || (z >= 72 && z <= 86) || z >= 90;
        EXPECT_EQ(!table[z].shells.empty(), supported);
        EXPECT_EQ(!cores[z].channels.empty(), supported && z > 36);
        if (supported)
        {
            EXPECT_EQ(cores[z].n_core, z <= 36 ? 0 : z >= 72 ? 60 : z >= 55 && z <= 57 ? 46 : 28);
        }
        for (const auto& shell : table[z].shells)
        {
            EXPECT_FALSE(shell.alpha.empty());
            EXPECT_EQ(shell.alpha.size(), shell.coeff.size());
            EXPECT_GE(shell.l, 0);
            EXPECT_LE(shell.l, z >= 90 ? 4 : 3);
        }
    }
}

// PySCF 2.15.1, spherical def2-mTZVP, sum bas_nctr by bas_angular.
// Signed contraction entries from the Th block of the published table.
TEST(Def2mTZVP, BasisTablePreservesContractionColumns)
{
    EXPECT_STREQ(basis_set_name(kBasis), "def2-mTZVP");
    EXPECT_EQ(angular_convention(kBasis), basis_data::AngularConvention::Spherical);
    const auto& table = internal::basis_table(kBasis);
    using Counts = std::array<int, 5>;
    for (const auto& [z, expected] : std::array<std::pair<int, Counts>, 5>{{{1, {3, 0, 0, 0, 0}},
                                                                            {7, {5, 3, 1, 0, 0}},
                                                                            {8, {5, 3, 2, 0, 0}},
                                                                            {53, {6, 5, 3, 0, 0}},
                                                                            {90, {10, 9, 5, 4, 1}}}})
    {
        Counts counts{};
        for (const auto& shell : table.at(z).shells)
            ++counts.at(shell.l);
        ASSERT_EQ(counts, expected) << z;
    }
    const auto& th = table[90].shells;
    EXPECT_EQ(th[2].alpha, (std::vector<double>{54.644946, 31.908148, 18.614193}));
    EXPECT_EQ(th[2].coeff, (std::vector<double>{0.040305, -0.215033, 0.706484}));
    EXPECT_EQ(th.back().alpha, (std::vector<double>{0.32}));
    EXPECT_EQ(table[8].shells.front().alpha.size(), 6U);
}

TEST(Def2mTZVP, OverlapProjectsThoriumToSphericalAOs)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 90;
    AtomList atoms{frame, 4};
    atoms.apply_ecp(internal::default_orbital_ecp(kBasis));
    EXPECT_EQ(atoms.n_electrons, 26);
    EXPECT_EQ(atoms.atoms[0].Z, 30);
    const ShellList shells{atoms, kBasis};
    EXPECT_EQ(shells.n_basis, 122);
    xt::xtensor<double, 2> transform;
    const auto overlap = internal::IntegralWorkspace::overlap(shells, &transform);
    ASSERT_EQ(overlap.shape(0), 99U);
    ASSERT_EQ(overlap.shape(1), 99U);
    for (int i = 0; i < 99; ++i)
        EXPECT_NEAR(overlap(i, i), 1.0, 1e-12);
}

TEST(Def2mTZVP, ShellListRequiresCoreOnlyForRealCenters)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 90;
    AtomList atoms{frame};
    EXPECT_TRUE(atoms.apply_ecp("def2-ECP").empty());
    EXPECT_THROW(ShellList(atoms, kBasis), std::invalid_argument);
    EXPECT_THROW(atoms.apply_ecp(internal::default_orbital_ecp(kBasis), true), std::runtime_error);
    AtomList ghost{frame, 0, {0}};
    EXPECT_TRUE(ghost.apply_ecp(internal::default_orbital_ecp(kBasis)).empty());
    EXPECT_EQ(ShellList(ghost, kBasis).n_basis, 122);
    frame.span(kAtom_atomic_number)[0] = 87;
    EXPECT_THROW(ShellList(AtomList{frame}, kBasis), std::runtime_error);
}
} // namespace
