#include "bond_angle_helpers.h"

TEST(BondClass2, LaunchQuarticDerivative) {
    auto frame = molecule();
    frame.add_bond(tags[0], tags[1], 87);
    cpu::BondClass2 bond({{87, 0.85, 2.4, -1.7, 3.8}, {3, 0, 0, 0, 0}});
    test::check_derivatives(
        frame, bond, kEnergyBond, points, [](const Positions& x) {
            const double dr = (x[1] - x[0]).norm() - 0.85;
            return 2.4 * std::pow(dr, 2) - 1.7 * std::pow(dr, 3)
                   + 3.8 * std::pow(dr, 4);
        });
}

TEST(BondClass2, LaunchMissingTypeAfterTopologyChange) {
    auto frame = molecule();
    frame.add_bond(tags[0], tags[1], 87);
    cpu::BondClass2 bond({{87, 1, 2, 3, 4}});
    cpu::Context runtime;
    bond.build({runtime, frame});
    bond.launch({runtime, frame, 0, 0});
    const double initial = frame.meta.get(kEnergy);
    frame.add_bond(tags[1], tags[2], 86);
    EXPECT_THROW(bond.launch({runtime, frame, 0, 1}), std::invalid_argument);
    EXPECT_EQ(frame.meta.get(kEnergy), initial);
    EXPECT_THROW(bond.launch({runtime, frame, 0, 1}), std::invalid_argument);
}
