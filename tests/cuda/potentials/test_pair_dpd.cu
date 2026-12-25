#include <algorithm>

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

TEST(PairDpd, LaunchMatchesCpuAcrossPartialTile) {
    using namespace ATV;
    constexpr int n = 33;
    cpu::Frame a(n), b(n);
    for (auto* f : {&a, &b}) {
        f->box = cpu::Box::cubic(56);
        // A connected zigzag spans at least two tiles. Scramble the rows
        // so the packed lane cannot serve as the velocity column index.
        for (int row = 0; row < n; ++row) {
            const int i = (row * 17) % n;
            f->span(kAtom_tag)[row] = 101 + i;
            f->span(kAtom_type)[row] = (i / 2) % 2;
            f->span(kAtom_mass)[row] = 1;
            f->span(kAtom_x)[row] = 2 + 3 * (i / 2) + i % 2;
            f->span(kAtom_y)[row] = 4 + 0.5 * (i % 2);
            f->span(kAtom_z)[row] = 4 + 0.25 * (i % 2);
            f->span(kAtom_vx)[row] = 0.125 * (i % 5);
            f->span(kAtom_vy)[row] = 0.25 * (i % 3);
            f->span(kAtom_vz)[row] = -0.0625 * i;
        }
    }
    const std::vector<std::vector<double>> amplitudes{{25, 17}, {17, 31}};
    cpu::Evaluate host;
    cuda::Evaluate device;
    host.set_units("metal");
    device.set_units("metal");
    host.set_neighbor(cpu::md::NeighborList<>{3, 0.3});
    device.set_neighbor(cuda::NeighborList{3, 0.3});
    host.set_evaluator(cpu::PairDpd{amplitudes, 0.1, 300, 2.5, 0.005});
    device.set_evaluator(cuda::PairDpd{amplitudes, 0.1, 300, 2.5, 0.005});
    host.build();
    device.build();
    host.run(a);
    device.run(b);

    radial::check(a.meta.get(kEnergy), b.meta.get(kEnergy));
    for (int i = 0; i < 6; ++i)
        radial::check(a.meta.get(kStress)[i], b.meta.get(kStress)[i]);
    const auto tags = b.span(kAtom_tag);
    for (int i = 0; i < n; ++i) {
        const auto j =
            std::find(tags.begin(), tags.end(), a.span(kAtom_tag)[i]);
        ASSERT_NE(j, tags.end());
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            radial::check(a.span(key)[i], b.span(key)[j - tags.begin()]);
    }
}
