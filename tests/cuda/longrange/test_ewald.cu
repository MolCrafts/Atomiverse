/// @file tests/cuda/longrange/test_ewald.cu
/// @brief Unit tests of `cuda::KSpaceEwald` (cuda/longrange/ewald.cuh,
///        src/cuda/longrange/ewald.cu) under a changing cell: the reciprocal
///        virial against central energy differences, and the refreshed device
///        tables against an independent build (kspace_virial_helpers.h).

#include <gtest/gtest.h>

#include "atomiverse/cuda/longrange/ewald.cuh"

#include "cuda/longrange/kspace_virial_helpers.h"

namespace lr = atv_test::longrange;

TEST(KSpaceEwald, LaunchVirialMatchesStrainDerivativeOnOrthorhombicNeutralCell)
{
    lr::check_virial<ATV::cuda::KSpaceEwald>(lr::kEvenOrtho, true, "ewald-ortho-neutral");
}

TEST(KSpaceEwald, LaunchVirialMatchesStrainDerivativeOnTriclinicChargedCell)
{
    lr::check_virial<ATV::cuda::KSpaceEwald>(lr::kOddTriclinic, false, "ewald-triclinic-charged");
}

TEST(KSpaceEwald, LaunchRefreshesTablesWhenCellChanges) { lr::check_changed_cell<ATV::cuda::KSpaceEwald>(); }

TEST(KSpaceEwald, InvalidateInputsRenewsBackgroundOfChangedCharges)
{
    lr::check_changed_charges<ATV::cuda::KSpaceEwald>();
}

TEST(KSpaceEwald, ProfileCategoryIsKspace)
{
    EXPECT_EQ(ATV::cuda::KSpaceEwald(0.3).profile_category(), ATV::ProfileCategory::kspace);
}

TEST(KSpaceEwald, ConstructorRejectsInvalidSplitAndAccuracy)
{
    EXPECT_THROW(ATV::cuda::KSpaceEwald(0.0), std::invalid_argument);
    EXPECT_THROW(ATV::cuda::KSpaceEwald(0.3, 0.0), std::invalid_argument);
    EXPECT_THROW(ATV::cuda::KSpaceEwald(0.3, 1.0), std::invalid_argument);
}
