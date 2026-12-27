#include "atomiverse/cuda/potentials/bond_morse.cuh"
#include "cuda/potentials/energy_term_helpers.h"

namespace {
using namespace ATV;
using atv_test::potentials::ChainsDeviceInput;
using Style = ATV::cuda::BondMorse;

TEST(BondMorse, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(Style({}, {}, {}), std::invalid_argument);
    EXPECT_THROW(Style({1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(Style({1}, {0}, {1}), std::invalid_argument);
    EXPECT_THROW(Style({1}, {1}, {INFINITY}), std::invalid_argument);
}

TEST(BondMorse, LaunchProjectsPeriodicChainWithIndependentTallies) {
    // A 3-4-5 image crossing and a compressed axial bond share atom 1.
    // The final two bonds are coincident and at equilibrium respectively.
    const double a = std::log(2.);
    for (bool forces : {false, true})
        for (bool energy : {false, true})
            for (bool stress : {false, true}) {
                cpu::Frame host(5);
                host.box = cpu::Box::cubic(atv_test::potentials::kBondedBox);
                const double x[] = {12, 1, 2, 2, 4};
                for (int i = 0; i < 5; ++i) {
                    host.span(kAtom_tag)[i] = i;
                    host.span(kAtom_mass)[i] = 1;
                    host.span(kAtom_x)[i] = x[i];
                    host.span(kAtom_y)[i] = i ? 5 : 1;
                    host.span(kAtom_z)[i] = 0;
                    host.span(kAtom_fx)[i] = host.span(kAtom_fy)[i] =
                        host.span(kAtom_fz)[i] = 0;
                }
                host.rebuild_tag_index(0, 5);
                for (int i = 0; i < 4; ++i)
                    host.add_bond(i, i + 1, i != 0);
                ChainsDeviceInput in(host);
                Style bond({10, 2}, {a, a}, {4, 2});
                bond.build({in.context, in.frame});
                ATV::cuda::LaunchContext ctx{in.context, in.frame, 0, 0};
                ctx.forces_requested = forces;
                ctx.energy_requested = energy;
                ctx.stress_requested = stress;
                bond.launch(ctx);
                ATV::cuda::to_cpu(in.frame, host);
                bond.destroy({in.context, in.frame});
                const double fx[] = {3 * a, -11 * a, 8 * a, 0, 0};
                for (int i = 0; i < 5; ++i)
                    EXPECT_NEAR(host.span(kAtom_fx)[i], forces ? fx[i] : 0,
                                1e-10);
                EXPECT_NEAR(host.span(kAtom_fy)[0], forces ? 4 * a : 0, 1e-10);
                EXPECT_NEAR(host.meta.get(kEnergyBond), energy ? 22.5 : 0,
                            1e-10);
                EXPECT_NEAR(host.meta.get(kEnergy), energy ? 22.5 : 0, 1e-10);
                EXPECT_NEAR(host.meta.get(kStress)[0], stress ? -a : 0, 1e-10);
                EXPECT_NEAR(host.meta.get(kStress)[1], stress ? -16 * a : 0,
                            1e-10);
                EXPECT_NEAR(host.meta.get(kStress)[3], stress ? -12 * a : 0,
                            1e-10);
            }
}

TEST(BondMorse, LaunchRejectsOutOfRangeTypesAcrossBlocks) {
    for (int type : {-1, 2}) {
        auto host = atv_test::potentials::chains_frame(23);
        host.span(kAtom_bond_type)(host.nlocal() - 2, 0) = type;
        ChainsDeviceInput in(host);
        Style bond({1, 2}, {1, 1}, {1, 1});
        bond.build({in.context, in.frame});
        bond.launch({in.context, in.frame, 0, 0});
        try {
            ATV::cuda::to_cpu(in.frame, host);
            FAIL() << "Accepted bond type " << type;
        } catch (const std::runtime_error& e) {
            EXPECT_NE(std::string(e.what()).find("BondMorse"),
                      std::string::npos);
            EXPECT_EQ(std::string(e.what()).find("AngleFourier"),
                      std::string::npos);
        }
        bond.destroy({in.context, in.frame});
    }
}
} // namespace
