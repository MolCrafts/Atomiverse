/// @file tests/semiempirical/test_nddo_parameters.cpp
/// @brief Unit tests of the free functions of semiempirical/nddo_parameters.h:
///        `nddo_parameter` (method dispatch to the MNDO / PM3 rows, whose
///        derived columns must be the MOPAC `calpar.F90` functions of the
///        row's own parameters) and `nddo_atomic_heat_kcal_mol`.

#include <stdexcept>

#include <gtest/gtest.h>

#include "atomiverse/semiempirical/nddo_parameters.h"

#include "semiempirical/calpar_helpers.h"

using namespace ATV::semiempirical;
using atv_test::semiempirical::expect_row_matches_calpar;

TEST(NddoParameters, NddoParameterGivesMndoAndPm3TheirOwnChnoRows)
{
    for (const auto method : {SemiEmpiricalMethod::MNDO, SemiEmpiricalMethod::PM3})
    {
        SCOPED_TRACE(nddo_method_name(method));
        int rows = 0;
        for (int z = 1; z <= 100; ++z)
        {
            const auto* p = nddo_parameter(method, z);
            const bool chno = z == 1 || z == 6 || z == 7 || z == 8;
            ASSERT_EQ(p != nullptr, chno) << "Z=" << z;
            if (!p)
                continue;
            ++rows;
            expect_row_matches_calpar(*p);
            EXPECT_EQ(p->n_orbitals, z == 1 ? 1 : 4);
            EXPECT_EQ(p->core_charge, p->ios + p->iop + p->iod);
            int gaussians = 0;
            for (double term : p->guess1)
                gaussians += static_cast<int>(term != 0);
            EXPECT_EQ(gaussians, method == SemiEmpiricalMethod::MNDO ? 0 : 2);
        }
        EXPECT_EQ(rows, 4);
    }
}

TEST(NddoParameters, NddoParameterReturnsNullForUnknownMethod)
{
    const auto invalid = static_cast<SemiEmpiricalMethod>(999);
    EXPECT_EQ(nddo_parameter(invalid, 8), nullptr);
}

TEST(NddoParameters, NddoAtomicHeatKcalMolRejectsUnknownMethodAndMissingRow)
{
    const auto invalid = static_cast<SemiEmpiricalMethod>(999);
    EXPECT_THROW(nddo_atomic_heat_kcal_mol(invalid, 8), std::invalid_argument);
    EXPECT_THROW(nddo_atomic_heat_kcal_mol(SemiEmpiricalMethod::PM3, 16), std::invalid_argument);
}
