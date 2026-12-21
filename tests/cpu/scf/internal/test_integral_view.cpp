/// @file tests/cpu/scf/internal/test_integral_view.cpp
/// @brief Unit tests of `cpu::scf::internal::IntegralView`
///        (cpu/scf/internal/integral_view.h). No SCF.

#ifdef ATV_HAS_HF

#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/ecp_def2.h"
#include "atomiverse/cpu/scf/internal/integral_view.h"
#include "atomiverse/cpu/scf/internal/integrals.h"

using namespace ATV::cpu::scf;

TEST(IntegralView, ElementalAtomsRestoreEcpNuclearCharge) {
    internal::IntegralWorkspace ints;
    ints.atoms = {{6, {0.0, 0.0, 0.0}}, {25, {0.0, 0.0, 4.04}},
                  {1, {1.94, 0.0, -0.72}}};
    const basis_data::AtomEcp iodine_ecp{28, {}};
    ints.ecp_centers = {{{0.0, 0.0, 4.04}, &iodine_ecp, 1}};

    const auto atoms = ints.view().elemental_atoms();
    ASSERT_EQ(atoms.size(), 3u);
    EXPECT_EQ(atoms[0].Z, 6);
    EXPECT_EQ(atoms[1].Z, 53);
    EXPECT_EQ(atoms[2].Z, 1);
    EXPECT_EQ(atoms[1].pos[2], 4.04);
    EXPECT_EQ(ints.atoms[1].Z, 25);
}


#endif // ATV_HAS_HF
