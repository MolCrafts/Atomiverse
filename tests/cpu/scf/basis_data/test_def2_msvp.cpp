/// @file tests/cpu/scf/basis_data/test_def2_msvp.cpp
/// @brief Raw spherical def2-mSVP orbital rows, including the unsupported gaps.
#include <gtest/gtest.h>

#include "atomiverse/cpu/scf/basis_data/def2_msvp.h"
#include "support/reference.h"

namespace
{
struct Shell
{
    int l = 0;
    std::vector<double> alpha;
    std::vector<double> coeff;

    void read(atv_test::Reference& in) { in(l, alpha, coeff); }
};
} // namespace

// Psi4 v1.9.1, psi4/share/psi4/basis/def2-msvp.gbs orbital blocks, read with
// PySCF 2.15.1 gto.basis.parse_gaussian.load(..., optimize=False). One row
// per Z, preserving primitive order and signs before normalization.
TEST(Def2Msvp, Def2MsvpMatchesPublishedContractions)
{
    const auto rows = atv_test::Reference::load<std::vector<std::vector<Shell>>>("def2_msvp");
    const auto& table = ATV::cpu::scf::basis_data::def2_msvp();
    ASSERT_EQ(rows.size(), 87u);
    ASSERT_EQ(table.size(), rows.size());
    for (std::size_t z = 0; z < rows.size(); ++z)
    {
        SCOPED_TRACE(z);
        const auto& shells = table[z].shells;
        ASSERT_EQ(shells.size(), rows[z].size());
        for (std::size_t i = 0; i < shells.size(); ++i)
        {
            SCOPED_TRACE(i);
            EXPECT_EQ(shells[i].l, rows[z][i].l);
            EXPECT_EQ(shells[i].alpha, rows[z][i].alpha);
            EXPECT_EQ(shells[i].coeff, rows[z][i].coeff);
        }
    }
}
