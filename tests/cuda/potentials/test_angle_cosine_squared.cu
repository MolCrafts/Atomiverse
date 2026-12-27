#include "atomiverse/cpu/potentials/angle_cosine_squared.h"
#include "atomiverse/cuda/potentials/angle_cosine_squared.cuh"
#include "cuda/potentials/energy_term_helpers.h"

using namespace ATV;
using namespace atv_test::potentials;

TEST(AngleCosineSquared, ConstructorRejectsInvalidTables) {
    EXPECT_THROW(cuda::AngleCosineSquared({}, {}), std::invalid_argument);
    EXPECT_THROW(cuda::AngleCosineSquared({1}, {2, 3}), std::invalid_argument);
    EXPECT_THROW(cuda::AngleCosineSquared({1}, {NAN}), std::invalid_argument);
}

TEST(AngleCosineSquared, ProfileCategoryReportsBondedWork) {
    EXPECT_EQ(cuda::AngleCosineSquared({1}, {2}).profile_category(),
              ProfileCategory::bond);
}

TEST(AngleCosineSquared, RespaTermUsesAngleLevel) {
    EXPECT_EQ(cuda::AngleCosineSquared({1}, {2}).respa_term(),
              ATV::md::RespaTerm::angle);
}

TEST(AngleCosineSquared, BuildRejectsUnknownType) {
    ChainsDeviceInput input(chains_frame());
    cuda::AngleCosineSquared angle({1}, {2});
    EXPECT_THROW(angle.build({input.context, input.frame}), std::runtime_error);
}

TEST(AngleCosineSquared, LaunchReportsPerTypeAngleEnergy) {
    expect_bonded_term(cpu::AngleCosineSquared({1, 2}, {2, 1}),
                       cuda::AngleCosineSquared({1, 2}, {2, 1}), kEnergyAngle);
}

TEST(AngleCosineSquared, LaunchHonorsDisabledAndUnrequestedTallies) {
    auto host = chains_frame();
    ChainsDeviceInput input(host);
    cuda::AngleCosineSquared angle({1, 2}, {2, 1});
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

TEST(AngleCosineSquared, LaunchHandlesEmptyAndCollinearTriples) {
    for (int endpoint : {0, 1, -1}) {
        cpu::Frame host(3);
        host.box = cpu::Box::cubic(kBondedBox);
        for (int i = 0; i < 3; ++i) {
            host.span(kAtom_tag)[i] = i;
            host.span(kAtom_mass)[i] = 1;
        }
        host.rebuild_tag_index(0, 3);
        host.span(kAtom_x)[0] = kBondedBox - 1;
        host.span(kAtom_x)[2] = -2 * endpoint;
        if (endpoint)
            host.add_angle(0, 1, 2, 0);
        ChainsDeviceInput input(host);
        cuda::AngleCosineSquared angle({2}, {0});
        angle.build({input.context, input.frame});
        angle.launch({input.context, input.frame, 0, 0});
        cuda::to_cpu(input.frame, host);
        angle.destroy({input.context, input.frame});
        EXPECT_EQ(host.meta.get(kEnergyAngle), endpoint == -1 ? 8 : 0);
        for (int i = 0; i < 3; ++i) {
            EXPECT_EQ(host.span(kAtom_fx)[i], 0);
            EXPECT_EQ(host.span(kAtom_fy)[i], 0);
            EXPECT_EQ(host.span(kAtom_fz)[i], 0);
        }
        for (int c = 0; c < 6; ++c)
            EXPECT_EQ(host.meta.get(kStress)[c], 0);
    }
}

TEST(AngleCosineSquared, LaunchRejectsZeroArm) {
    cpu::Frame host(4);
    host.box = cpu::Box::cubic(kBondedBox);
    for (int i = 0; i < 4; ++i) {
        host.span(kAtom_tag)[i] = i;
        host.span(kAtom_mass)[i] = 1;
    }
    host.rebuild_tag_index(0, 4);
    host.span(kAtom_x)[2] = 1;
    host.span(kAtom_y)[3] = 1;
    host.add_angle(0, 1, 2, 0); // coincident first and central atoms
    host.add_angle(2, 1, 3, 0); // right angle in the same block
    ChainsDeviceInput input(host);
    cuda::AngleCosineSquared angle({2}, {0});
    angle.build({input.context, input.frame});
    angle.launch({input.context, input.frame, 0, 0});
    double energy;
    ATV_CUDA_CHECK(cudaMemcpy(&energy, &input.frame.scalars->energy_angle,
                              sizeof(energy), cudaMemcpyDeviceToHost));
    EXPECT_EQ(energy, 2);
    EXPECT_THROW(cuda::to_cpu(input.frame, host), std::runtime_error);
    angle.destroy({input.context, input.frame});
}
