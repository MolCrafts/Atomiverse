#include "bonded_parity_helpers.h"

TEST(ImproperClass2, LaunchMatchesCpu) {
    expect_parity(cpu::ImproperClass2(impropers()),
                  cuda::ImproperClass2(impropers()), kEnergyImproper);
}

// A tuple type without a row is refused at build, naming the type.
