#include "bonded_parity_helpers.h"

TEST(BondClass2, LaunchMatchesCpu) {
    expect_parity(cpu::BondClass2(bonds()), cuda::BondClass2(bonds()),
                  kEnergyBond);
}

TEST(BondClass2, BuildRejectsMissingRow) {
    cpu::Frame host = chains();
    DeviceInput input(host);
    cuda::BondClass2 style({bonds()[0]});
    try {
        style.build({input.context, input.frame});
        FAIL() << "built without a row for type " << kTypeB;
    } catch (const std::invalid_argument& e) {
        EXPECT_NE(std::string(e.what()).find("17"), std::string::npos)
            << e.what();
    }
}
