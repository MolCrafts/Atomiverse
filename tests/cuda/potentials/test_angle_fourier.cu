#include "atomiverse/cpu/potentials/angle_fourier.h"
#include "atomiverse/cuda/potentials/angle_fourier.cuh"
#include "cuda/potentials/energy_term_helpers.h"

using namespace ATV;
using namespace atv_test::potentials;

TEST(AngleFourier, LaunchMatchesCpuOnWrappedChains) {
    auto frame = chains_frame();
    cpu::AngleFourier reference({1.25, 2}, {-1, 2}, {0.5, -0.75},
                                {-0.25, 0.625});
    ATV::cuda::AngleFourier angle(reference.rows());
    ChainsDeviceInput input(frame);
    cpu::Context ctx;
    reference.build({ctx, frame});
    reference.launch({ctx, frame, 0, 0, true, true});
    reference.destroy({ctx, frame});
    angle.build({input.context, input.frame});
    angle.launch({input.context, input.frame, 0, 0});
    auto result = chains_frame();
    ATV::cuda::to_cpu(input.frame, result);
    angle.destroy({input.context, input.frame});
    expect_only_term(result, frame, kEnergyAngle, kParity);
    for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
        for (int i = 0; i < frame.nlocal(); ++i)
            EXPECT_NEAR(result.span(key)[i], frame.span(key)[i],
                        rel(frame.span(key)[i], kParity));
    for (int c = 0; c < 6; ++c)
        EXPECT_NEAR(result.meta.get(kStress)[c], frame.meta.get(kStress)[c],
                    rel(frame.meta.get(kStress)[c], kParity));
}

TEST(AngleFourier, BuildRejectsMissingType) {
    auto frame = chains_frame();
    ChainsDeviceInput input(frame);
    ATV::cuda::AngleFourier angle({1}, {2}, {3}, {4});
    EXPECT_THROW(angle.build({input.context, input.frame}),
                 std::invalid_argument);
}
