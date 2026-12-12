#include "bonded_parity_helpers.h"

TEST(DihedralClass2, LaunchMatchesCpu) {
    expect_parity(cpu::DihedralClass2(dihedrals()),
                  cuda::DihedralClass2(dihedrals()), kEnergyDihedral);
}
