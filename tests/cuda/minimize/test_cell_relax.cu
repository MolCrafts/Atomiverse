#include "cuda/minimize/cell_relax_helpers.h"
#include <gtest/gtest.h>

using namespace ATV;

TEST(IsotropicCellRelax, LaunchScalesAllEdges)
{
    cuda::minimizer::IsotropicCellRelax cell(-1);
    atv_test::minimize::expect_cell_update(cell, 1.125, 11.25);
}

TEST(AnisotropicCellRelax, LaunchPreservesMaskedEdge)
{
    cuda::minimizer::AnisotropicCellRelax cell(-1, 1);
    cell.set_relaxed_axes(true, true, false);
    atv_test::minimize::expect_cell_update(cell, 1.125, 10);
}

TEST(AnisotropicCellRelax, SetRelaxedAxesRejectsFrozenCell)
{
    cuda::minimizer::AnisotropicCellRelax cell;
    EXPECT_THROW(cell.set_relaxed_axes(false, false, false), std::invalid_argument);
}

TEST(JointIsotropicRelax, LaunchScalesDisplacedAtom)
{
    cuda::minimizer::JointIsotropicRelax cell(-1, 0.125);
    atv_test::minimize::expect_cell_update(cell, (1 + 0.125) * 1.125, 11.25);
}

TEST(PressureConverged, ConstructorRejectsZeroTolerance)
{
    EXPECT_THROW(cuda::PressureConverged(0, 0), std::invalid_argument);
}

TEST(StressConverged, ConstructorRejectsEmptyMask)
{
    EXPECT_THROW(cuda::StressConverged(0, 1, false, false, false), std::invalid_argument);
}
