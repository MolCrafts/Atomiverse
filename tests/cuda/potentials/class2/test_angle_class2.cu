#include "bonded_parity_helpers.h"

TEST(AngleClass2, LaunchMatchesCpu) {
    expect_parity(cpu::AngleClass2(angles()), cuda::AngleClass2(angles()),
                  kEnergyAngle);
}
