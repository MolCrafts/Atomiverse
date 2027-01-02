#include "atomiverse/cuda/semiempirical/gfn1.cuh"
#include "cuda/open_space_helpers.h"
#include <gtest/gtest.h>

namespace
{
using ATV::cuda::semiempirical::GFN1;
TEST(GFN1, LaunchKeepsAMoleculeAcrossTheCellFaceWhole)
{
    atv_test::check_molecule_across_face([](ATV::cuda::Evaluate& eval) { eval.set_evaluator(GFN1{}); });
}

} // namespace
