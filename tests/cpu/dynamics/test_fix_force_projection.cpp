#include "force_projection_helpers.h"

using ATV::cpu::md::FixLineForce;
using ATV::cpu::md::FixPlaneForce;

TEST(FixLineForce, ConstructorRejectsInvalidDirectionAndType) {
    atv_test::invalid_projection_arguments<FixLineForce>();
}
TEST(FixPlaneForce, ConstructorRejectsInvalidDirectionAndType) {
    atv_test::invalid_projection_arguments<FixPlaneForce>();
}

TEST(FixLineForce, BuildRequiresPositiveTypesOnlyForSelection) {
    atv_test::projection_types<FixLineForce>();
}
TEST(FixPlaneForce, BuildRequiresPositiveTypesOnlyForSelection) {
    atv_test::projection_types<FixPlaneForce>();
}

TEST(FixLineForce, LaunchUsesCurrentOwnedTypesWhenForcesRequested) {
    atv_test::project_current_rows<FixLineForce>(3, 0);
}
TEST(FixPlaneForce, LaunchUsesCurrentOwnedTypesWhenForcesRequested) {
    atv_test::project_current_rows<FixPlaneForce>(0, 4);
}

// (1,3,9) = (2,-3,5) + (-1,6,4), with perpendicular summands.
TEST(FixLineForce, InitializeForcesKeepsParallelComponentIndependentOfScale) {
    atv_test::project_initial_force<FixLineForce>({2, -3, 5});
}
TEST(FixPlaneForce,
     InitializeForcesKeepsOrthogonalComponentIndependentOfScale) {
    atv_test::project_initial_force<FixPlaneForce>({-1, 6, 4});
}
