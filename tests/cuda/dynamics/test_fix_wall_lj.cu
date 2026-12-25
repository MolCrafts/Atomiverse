#include "atomiverse/cpu/dynamics/fix_wall_lj.h"
#include "atomiverse/cuda/dynamics/fix_wall_lj.cuh"
#include "wall_lj_helpers.h"

using ATV::cuda::md::FixWallLJ126;
using ATV::cuda::md::FixWallLJ93;

TEST(FixWallLJ93, LaunchMatchesCpuAcrossCutoffAndPartialBlocks) {
    atv_test::compare_wall<ATV::cpu::md::FixWallLJ93, FixWallLJ93>(-1);
}
TEST(FixWallLJ126, LaunchMatchesCpuAcrossCutoffAndPartialBlocks) {
    atv_test::compare_wall<ATV::cpu::md::FixWallLJ126, FixWallLJ126>(1);
}
TEST(FixWallLJ93, OnRetrieveReportsFirstContactAndResets) {
    atv_test::wall_contact<FixWallLJ93>();
}
TEST(FixWallLJ126, OnRetrieveReportsFirstContactAndResets) {
    atv_test::wall_contact<FixWallLJ126>();
}
