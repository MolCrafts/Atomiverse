#include "atomiverse/cpu/potentials/pair_dpd.h"
#include "atomiverse/cuda/potentials/pair_dpd.cuh"
#include "energy_term_helpers.h"
#include "radial_helpers.h"

TEST(PairDpd, LaunchMatchesCpuWithNoiseAndConservativeVirial) {
    ATV::cpu::PairDpd host{25, 4.5, 300, 2.5, 0.005, 37291};
    ATV::cuda::PairDpd device{25, 4.5, 300, 2.5, 0.005, 37291};
    host.set_step(17);
    device.set_step(17);
    radial::compare(std::move(host), std::move(device));
}

TEST(PairDpd, LaunchMatchesCpuForMovingTypedImagePair) {
    using namespace ATV;
    const std::vector<std::vector<double>> amplitudes{{25, 17}, {17, 31}};
    radial::compare(cpu::PairDpd{amplitudes, 4.5, 300, 2.5, 0.005, 37291},
                    cuda::PairDpd{amplitudes, 4.5, 300, 2.5, 0.005, 37291},
                    [](cpu::Frame& f) {
                        f.span(kAtom_type)[0] = 1;
                        f.span(kAtom_vx)[0] = 0.25;
                        f.span(kAtom_vy)[1] = 0.125;
                        f.span(kAtom_vz)[0] = 0.5;
                    });
}

TEST(PairDpd, ConstructorRejectsAsymmetricMatrix) {
    EXPECT_THROW((ATV::cuda::PairDpd{{{1, 2}, {3, 1}}, 1, 1, 2, 0.01}),
                 std::invalid_argument);
}

TEST(PairDpd, BuildRejectsOutOfRangeType) {
    using namespace ATV;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_mass)[0] = 1;
    cuda::Evaluate eval;
    eval.set_neighbor(cuda::NeighborList{3, 0.3});
    eval.set_evaluator(
        cuda::PairDpd{std::vector<std::vector<double>>{{25}}, 1, 1, 2, 0.01});
    eval.build();
    EXPECT_THROW(eval.run(f), std::invalid_argument);
}

TEST(PairDpd, BuildRejectsMissingVelocity) {
    using namespace atv_test::potentials;
    ChainsDeviceInput input(chains_frame());
    auto* vx = std::exchange(input.frame.atoms.vx, nullptr);
    ATV::cuda::PairDpd pair{25, 4.5, 1, 1, 0.005};
    EXPECT_THROW(pair.build({input.context, input.frame}),
                 std::invalid_argument);
    input.frame.atoms.vx = vx;
}
