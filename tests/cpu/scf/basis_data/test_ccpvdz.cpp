#include "atomiverse/cpu/scf/basis_data/ccpvdz.h"
#include "cpu/scf/basis_data/basis_table_helpers.h"
#include <gtest/gtest.h>

// PySCF 2.15.1 cc-pVDZ oxygen, after splitting general contractions.
TEST(Ccpvdz, CcpvdzHasOxygenDPolarization) {
    const auto& oxygen = ATV::cpu::scf::basis_data::ccpvdz().at(8);
    EXPECT_EQ(atv_test::basis_data::l_seq(oxygen),
              (std::vector<int>{0, 0, 0, 1, 1, 2}));
    EXPECT_EQ(atv_test::basis_data::n_cart(oxygen), 15);
    EXPECT_EQ(atv_test::basis_data::n_sph(oxygen), 14);
}
