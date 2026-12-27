#include "atomiverse/core/units.h"
#include "atomiverse/cpu/potentials/angle_charmm.h"
#include "atomiverse/cuda/potentials/angle_charmm.cuh"
#include "cuda/potentials/energy_term_helpers.h"

using namespace ATV;
using namespace atv_test::potentials;

TEST(AngleCharmm, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(cuda::AngleCharmm({}, {}, {}, {}), std::invalid_argument);
    EXPECT_THROW(cuda::AngleCharmm({1}, {1}, {2}, {2, 3}),
                 std::invalid_argument);
    EXPECT_THROW(cuda::AngleCharmm({1}, {1}, {NAN}, {2}),
                 std::invalid_argument);
}

TEST(AngleCharmm, BuildRejectsUnknownType) {
    ChainsDeviceInput input(chains_frame());
    cuda::AngleCharmm angle({1}, {2}, {0}, {0});
    EXPECT_THROW(angle.build({input.context, input.frame}), std::runtime_error);
}

TEST(AngleCharmm, LaunchReportsCombinedAngleEnergy) {
    expect_bonded_term(cpu::AngleCharmm({1, 2}, {2, 1}, {3, 4}, {1, 2}),
                       cuda::AngleCharmm({1, 2}, {2, 1}, {3, 4}, {1, 2}),
                       kEnergyAngle);
}

TEST(AngleCharmm, LaunchUsesLegImagesAndHandlesCoincidentEndpoints) {
    cpu::Frame host(6);
    host.box = cpu::Box::cubic(kBondedBox);
    for (int i = 0; i < 6; ++i) {
        host.span(kAtom_tag)[i] = i;
        host.span(kAtom_mass)[i] = 1;
    }
    host.rebuild_tag_index(0, 6);
    // Legs (-6,0) and (0,4.5) have distance 7.5 across a 14-unit cell.
    host.span(kAtom_x)[0] = 8;
    host.span(kAtom_y)[2] = 4.5;
    host.span(kAtom_x)[3] = host.span(kAtom_x)[5] = 1;
    host.add_angle(0, 1, 2, 0);
    host.add_angle(3, 4, 5, 1);
    ChainsDeviceInput input(host);
    cuda::AngleCharmm angle({2, 0}, {units::pi / 2 - 0.5, 0}, {2.5, 1},
                            {6.5, 2});
    angle.build({input.context, input.frame});
    angle.launch({input.context, input.frame, 0, 0});
    cuda::to_cpu(input.frame, host);
    angle.destroy({input.context, input.frame});
    constexpr auto tol = atv_test::tolerance<cuda::force_t>(1e-11, 16 * 14);
    EXPECT_NEAR(host.meta.get(kEnergyAngle), 7, tol);
    EXPECT_NEAR(host.span(kAtom_fx)[0], 4, tol);
    EXPECT_NEAR(host.span(kAtom_fy)[0], 3 + 2. / 6, tol);
    EXPECT_NEAR(host.span(kAtom_fx)[2], -4 - 2. / 4.5, tol);
    EXPECT_NEAR(host.span(kAtom_fy)[2], -3, tol);
    EXPECT_NEAR(host.span(kAtom_fx)[1], 2. / 4.5, tol);
    EXPECT_NEAR(host.meta.get(kStress)[0], -24, tol);
    EXPECT_NEAR(host.meta.get(kStress)[3], -20, tol);
    for (int i = 3; i < 6; ++i)
        EXPECT_EQ(host.span(kAtom_fx)[i], 0);
}

TEST(AngleCharmm, LaunchHonorsDisabledAndUnrequestedTallies) {
    auto host = chains_frame();
    ChainsDeviceInput input(host);
    cuda::AngleCharmm angle({1, 2}, {2, 1}, {0, 0}, {1, 2});
    angle.build({input.context, input.frame});
    // First angle has type zero, a device-resident false predicate.
    input.context.opt.enabled = input.frame.angles.type;
    angle.launch({input.context, input.frame, 0, 0});
    cuda::to_cpu(input.frame, host);
    EXPECT_EQ(host.span(kAtom_fx)[0], 0);
    input.context.opt.enabled = nullptr;
    cuda::LaunchContext ctx{input.context, input.frame, 0, 0};
    ctx.energy_requested = ctx.stress_requested = false;
    angle.launch(ctx);
    cuda::to_cpu(input.frame, host);
    angle.destroy({input.context, input.frame});
    EXPECT_EQ(host.meta.get(kEnergyAngle), 0);
    for (int c = 0; c < 6; ++c)
        EXPECT_EQ(host.meta.get(kStress)[c], 0);
    EXPECT_NE(host.span(kAtom_fx)[0], 0);
}
