/// @file tests/cuda/minimize/test_fire.cu
/// @brief FIRE move parity and periodic image bookkeeping.
#include "atomiverse/cpu/minimize/fire.h"
#include "atomiverse/cuda/minimize/fire.cuh"
#include "cuda/minimize/image_flag_helpers.h"

using namespace ATV;

TEST(FIRE, LaunchWrapsAtomAndCountsImageCrossing) {
    ATV::cuda::minimizer::FIRE fire;
    fire.dt0 = 0.5;
    atv_test::minimize::expect_step_counts_crossing(fire, 0.2);
}

TEST(FIRE, LaunchMatchesCpuMixAcrossBlocksAndPowerReversal) {
    constexpr int n = 513;
    cpu::Frame host(n);
    host.box = cpu::Box::cubic(64);
    for (int i = 0; i < n; ++i) {
        host.span(kAtom_tag)[i] = i + 1;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_x)[i] = host.span(kAtom_y)[i] = host.span(kAtom_z)[i] =
            16;
    }
    atv_test::minimize::EdgeDevice dev(host);
    cpu::Context context;
    cpu::minimizer::FIRE cpu_fire;
    ATV::cuda::minimizer::FIRE gpu_fire;
    cpu_fire.dt0 = gpu_fire.dt0 = 0.25;
    cpu_fire.n_min = gpu_fire.n_min = 0;
    cpu_fire.alpha0 = gpu_fire.alpha0 = 0.5;
    cpu_fire.f_alpha = gpu_fire.f_alpha = 0.5;
    cpu_fire.f_inc = gpu_fire.f_inc = 1.5;
    cpu_fire.max_step = gpu_fire.max_step = 0;
    cpu_fire.build({context, host});
    gpu_fire.build({dev.context, dev.frame});
    constexpr auto move = minimizer::Phase::search_direction;
    for (auto [x, y] : {std::pair{5., 0.}, {3., 4.}, {4., 3.}, {-2., -1.}}) {
        host.span(kAtom_fx)[0] = x;
        host.span(kAtom_fy)[n - 1] = y;
        ATV::cuda::fixed_t fx{}, fy{};
        ASSERT_TRUE(ATV::cuda::encode_force(x, fx));
        ASSERT_TRUE(ATV::cuda::encode_force(y, fy));
        ATV_CUDA_CHECK(cudaMemcpy(dev.frame.atoms.fx, &fx, sizeof(fx),
                                  cudaMemcpyHostToDevice));
        ATV_CUDA_CHECK(cudaMemcpy(dev.frame.atoms.fy + n - 1, &fy, sizeof(fy),
                                  cudaMemcpyHostToDevice));
        cpu_fire.launch({context, host, slot_of(move), 0});
        gpu_fire.launch(dev.at(move));
        cpu::Frame result(n);
        dev.retrieve(result);
        // Four moves within a 64 Å box, including final position storage.
        constexpr double tol =
            atv_test::tolerance<ATV::cuda::pos_t>(1e-12, 4 * 64);
        EXPECT_NEAR(result.span(kAtom_x)[0], host.span(kAtom_x)[0], tol);
        EXPECT_NEAR(result.span(kAtom_y)[n - 1], host.span(kAtom_y)[n - 1],
                    tol);
    }
    gpu_fire.destroy({dev.context, dev.frame});
}
