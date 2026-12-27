#include "atomiverse/cpu/potentials/bond_fene_expand.h"
#include "atomiverse/cuda/potentials/bond_fene_expand.cuh"
#include "cuda/potentials/energy_term_helpers.h"

namespace {
using namespace ATV;
using atv_test::potentials::ChainsDeviceInput;
using Style = ATV::cuda::BondFeneExpand;

cpu::Frame trimer(double distance = 1.5) {
    cpu::Frame frame(3);
    frame.box = cpu::Box::cubic(atv_test::potentials::kBondedBox);
    for (int i = 0; i < 3; ++i) {
        frame.span(kAtom_tag)[i] = i;
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 0;
        frame.span(kAtom_fx)[i] = frame.span(kAtom_fy)[i] =
            frame.span(kAtom_fz)[i] = 0;
    }
    frame.span(kAtom_x)[0] = 13.5;
    frame.span(kAtom_x)[1] = 0.5;
    frame.span(kAtom_x)[2] = 0.5 + distance;
    frame.rebuild_tag_index(0, 3);
    frame.add_bond(0, 1, 0);
    frame.add_bond(1, 2, 1);
    return frame;
}

TEST(BondFeneExpand, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(Style({30}, {1.5}, {1}, {1}, {}), std::invalid_argument);
    EXPECT_THROW(Style({30}, {1.5}, {-1}, {1}, {0}), std::invalid_argument);
}

TEST(BondFeneExpand,
     LaunchProjectsSignedCoreAndSpringAcrossImageWithIndependentTallies) {
    // First bond has s=-1, second is outside the core at s=1.5.
    for (bool energy : {false, true})
        for (bool stress : {false, true}) {
            auto host = trimer();
            ChainsDeviceInput in(host);
            Style bond({30, 12}, {1.5, 3}, {1, 1}, {1, 1}, {2, 0});
            bond.build({in.context, in.frame});
            ATV::cuda::LaunchContext ctx{in.context, in.frame, 0, 0};
            ctx.energy_requested = energy;
            ctx.stress_requested = stress;
            bond.launch(ctx);
            ATV::cuda::to_cpu(in.frame, host);
            bond.destroy({in.context, in.frame});
            EXPECT_NEAR(host.span(kAtom_fx)[0], -30, 1e-10);
            EXPECT_NEAR(host.span(kAtom_fx)[1], 54, 1e-10);
            EXPECT_NEAR(host.span(kAtom_fx)[2], -24, 1e-10);
            const double expected =
                1 - 33.75 * std::log(5. / 9) - 54 * std::log(0.75);
            EXPECT_NEAR(host.meta.get(kEnergy), energy ? expected : 0, 1e-10);
            EXPECT_NEAR(host.meta.get(kStress)[0], stress ? -6 : 0, 1e-10);
        }
}

TEST(BondFeneExpand, LaunchClampsWithoutFault) {
    auto host = trimer();
    ChainsDeviceInput in(host);
    Style bond({30, 12}, {1.5, 1.5}, {0, 0}, {1, 1}, {0, 0});
    bond.build({in.context, in.frame});
    bond.launch({in.context, in.frame, 0, 0});
    bond.on_retrieve({in.context, in.frame});
    ATV::cuda::to_cpu(in.frame, host);
    bond.destroy({in.context, in.frame});
    EXPECT_NEAR(host.span(kAtom_fx)[2], -180, 1e-10);
    EXPECT_NEAR(host.meta.get(kEnergy),
                -33.75 * std::log(5. / 9) - 13.5 * std::log(0.1), 1e-10);
}

TEST(BondFeneExpand,
     LaunchRejectsBothExtensionLimitsSingularGeometryAndUnknownTypes) {
    using Fault = ATV::cuda::ForceFault;
    auto check = [](double distance, Style bond, unsigned kind) {
        auto host = trimer(distance);
        ChainsDeviceInput in(host);
        bond.build({in.context, in.frame});
        bond.launch({in.context, in.frame, 0, 0});
        Fault fault{};
        ATV_CUDA_CHECK(cudaMemcpy(&fault, in.frame.force_fault, sizeof(fault),
                                  cudaMemcpyDeviceToHost));
        EXPECT_EQ(fault.kinds, kind);
        try {
            ATV::cuda::to_cpu(in.frame, host);
            FAIL() << "Expected a bond fault";
        } catch (const std::runtime_error& error) {
            const std::string message = error.what();
            EXPECT_EQ(message.find("GFN1"), std::string::npos);
            EXPECT_EQ(message.find("BondFeneExpand: invalid")
                          != std::string::npos,
                      kind == Fault::kFeneExpandInvalid);
            EXPECT_EQ(message.find("BondFeneExpand: overstretched")
                          != std::string::npos,
                      kind == Fault::kFeneExpandStretch);
        }
        bond.destroy({in.context, in.frame});
    };
    for (double shift : {-1.5, 4.5})
        check(1.5, Style({30, 12}, {1.5, 1.5}, {0, 0}, {1, 1}, {0, shift}),
              Fault::kFeneExpandStretch);
    for (double distance : {0., 1.5})
        check(distance, Style({30, 12}, {1.5, 1.5}, {0, 0}, {1, 1}, {0, 1.5}),
              Fault::kFeneExpandInvalid);
    check(1.5, Style({30}, {1.5}, {0}, {1}, {0}), Fault::kFeneExpandInvalid);
}

TEST(BondFeneExpand, LaunchReportsBondEnergy) {
    atv_test::potentials::expect_bonded_term(
        cpu::BondFeneExpand({30, 12}, {3, 3}, {1, 0}, {1, 1}, {0.1, -0.1}),
        Style({30, 12}, {3, 3}, {1, 0}, {1, 1}, {0.1, -0.1}), kEnergyBond);
}
} // namespace
