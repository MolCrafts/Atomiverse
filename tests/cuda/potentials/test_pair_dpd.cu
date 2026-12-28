#include "atomiverse/cpu/potentials/pair_dpd.h"
#include "atomiverse/cuda/potentials/pair_dpd.cuh"
#include "energy_term_helpers.h"
#include "radial_helpers.h"

TEST(PairDpd, GraphEpochTracksEffectiveStreamArguments)
{
    ATV::cuda::PairDpd pair{25, 4.5, 1, 2.5, 0.005};
    const auto initial = pair.graph_epoch();
    pair.set_step(0);
    pair.set_timestep(0.005);
    EXPECT_EQ(pair.graph_epoch(), initial);
    pair.set_step(-17);
    EXPECT_EQ(pair.graph_epoch(), initial + 1);
    pair.set_step(-17);
    EXPECT_EQ(pair.graph_epoch(), initial + 1);
    pair.set_timestep(0.01);
    EXPECT_EQ(pair.graph_epoch(), initial + 2);
    pair.set_timestep(0.01);
    EXPECT_THROW(pair.set_timestep(0), std::invalid_argument);
    EXPECT_EQ(pair.graph_epoch(), initial + 2);
}

TEST(PairDpd, DestroyRestoresSinglePointNoiseScale)
{
    using namespace ATV;
    using namespace atv_test::potentials;
    cpu::PairDpd host{25, 4.5, 300, 2.5, 0.02};
    cuda::PairDpd device{25, 4.5, 300, 2.5, 0.02};
    auto frame = chains_frame();
    auto copy = frame;

    // Different MD overrides prevent identical stale scales masking each other.
    host.set_timestep(0.01);
    device.set_timestep(0.005);
    const auto epoch = device.graph_epoch();
    {
        cpu::Evaluate cpu_eval;
        cuda::Evaluate gpu_eval;
        cpu_eval.set_neighbor(cpu::md::NeighborList<>{3, 0.3});
        gpu_eval.set_neighbor(cuda::NeighborList{3, 0.3});
        cpu_eval.set_evaluator_ref(host);
        gpu_eval.set_evaluator_ref(device);
        cpu_eval.build();
        gpu_eval.build();
        cpu_eval.run(frame);
        gpu_eval.run(copy);
    }
    EXPECT_EQ(device.graph_epoch(), epoch + 1);
    device.set_timestep(0.02);
    EXPECT_EQ(device.graph_epoch(), epoch + 1);
    radial::compare(std::move(host), std::move(device));
}

TEST(PairDpd, LaunchMatchesCpuWithNoiseAndConservativeVirial)
{
    ATV::cpu::PairDpd host{25, 4.5, 300, 2.5, 0.005, 37291};
    ATV::cuda::PairDpd device{25, 4.5, 300, 2.5, 0.005, 37291};
    host.set_step(17);
    device.set_step(17);
    radial::compare(std::move(host), std::move(device));
}

TEST(PairDpd, LaunchMatchesCpuForMovingTypedImagePair)
{
    using namespace ATV;
    const std::vector<std::vector<double>> amplitudes{{25, 17}, {17, 31}};
    radial::compare(cpu::PairDpd{amplitudes, 4.5, 300, 2.5, 0.005, 37291},
                    cuda::PairDpd{amplitudes, 4.5, 300, 2.5, 0.005, 37291}, [](cpu::Frame& f) {
                        f.span(kAtom_type)[0] = 1;
                        f.span(kAtom_vx)[0] = 0.25;
                        f.span(kAtom_vy)[1] = 0.125;
                        f.span(kAtom_vz)[0] = 0.5;
                    });
}

TEST(PairDpd, ConstructorRejectsAsymmetricMatrix)
{
    EXPECT_THROW((ATV::cuda::PairDpd{{{1, 2}, {3, 1}}, 1, 1, 2, 0.01}), std::invalid_argument);
}

TEST(PairDpd, BuildRejectsOutOfRangeType)
{
    using namespace ATV;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(12);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_mass)[0] = 1;
    cuda::Evaluate eval;
    eval.set_neighbor(cuda::NeighborList{3, 0.3});
    eval.set_evaluator(cuda::PairDpd{std::vector<std::vector<double>>{{25}}, 1, 1, 2, 0.01});
    eval.build();
    EXPECT_THROW(eval.run(f), std::invalid_argument);
}

TEST(PairDpd, BuildRejectsMissingVelocity)
{
    using namespace atv_test::potentials;
    ChainsDeviceInput input(chains_frame());
    auto* vx = std::exchange(input.frame.atoms.vx, nullptr);
    ATV::cuda::PairDpd pair{25, 4.5, 1, 1, 0.005};
    EXPECT_THROW(pair.build({input.context, input.frame}), std::invalid_argument);
    input.frame.atoms.vx = vx;
}

namespace
{
void check_by_tag(ATV::cpu::Frame& a, ATV::cpu::Frame& b)
{
    using namespace ATV;
    const int n = a.nlocal();
    ASSERT_EQ(n, b.nlocal());
    radial::check(a.meta.get(kEnergy), b.meta.get(kEnergy));
    for (int i = 0; i < 6; ++i)
        radial::check(a.meta.get(kStress)[i], b.meta.get(kStress)[i]);
    b.rebuild_tag_index(0, n);
    const auto& index = b.meta.get(cpu::kTagIndex);
    for (int i = 0; i < n; ++i)
    {
        const int j = index.at(a.span(kAtom_tag)[i]);
        for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
            radial::check(a.span(key)[i], b.span(key)[j]);
    }
}
} // namespace

TEST(PairDpd, LaunchPreservesSmallForceAfterThermostatCancellation)
{
    using namespace ATV;
    cpu::Frame a(2);
    a.box = cpu::Box::cubic(12);
    for (int i = 0; i < 2; ++i)
    {
        a.span(kAtom_tag)[i] = i + 1;
        a.span(kAtom_type)[i] = 0;
        a.span(kAtom_mass)[i] = 1;
        a.span(kAtom_x)[i] = 4 + 0.75 * i;
        a.span(kAtom_y)[i] = 4 + 0.5 * i;
        a.span(kAtom_z)[i] = 4 + 0.25 * i;
        a.span(kAtom_vx)[i] = i ? 0 : 0.25;
        a.span(kAtom_vy)[i] = i ? 0 : -0.125;
        a.span(kAtom_vz)[i] = i ? 0 : 0.5;
    }
    auto b = a;
    cpu::PairDpd host_pair{25, 4.5, 1, 2.5, 0.005, 37291};
    cuda::PairDpd device_pair{25, 4.5, 1, 2.5, 0.005, 37291};
    // At this draw the old single-word deposit lost over 1e-9 of Fz.
    host_pair.set_step(25126);
    device_pair.set_step(25126);
    cpu::Evaluate host;
    cuda::Evaluate device;
    host.set_units("lj");
    device.set_units("lj");
    host.set_neighbor(cpu::md::NeighborList<>{2.5, 0.3});
    device.set_neighbor(cuda::NeighborList{2.5, 0.3});
    host.set_evaluator_ref(host_pair);
    device.set_evaluator_ref(device_pair);
    host.build();
    device.build();
    host.run(a);
    device.run(b);
    ASSERT_GT(std::abs(a.span(kAtom_fz)[0]), 0);
    ASSERT_LT(std::abs(a.span(kAtom_fz)[0]), 0.001);
    check_by_tag(a, b);
}

TEST(PairDpd, LaunchMatchesCpuAcrossPartialTile)
{
    using namespace ATV;
    constexpr int n = 33;
    cpu::Frame a(n);
    cpu::Frame b(n);
    for (auto* f : {&a, &b})
    {
        f->box = cpu::Box::cubic(56);
        // A connected zigzag spans at least two tiles. Scramble the rows
        // so the packed lane cannot serve as the velocity column index.
        for (int row = 0; row < n; ++row)
        {
            const int i = f == &a ? row : (row * 17) % n;
            f->span(kAtom_tag)[row] = 101 + i;
            f->span(kAtom_type)[row] = (i / 2) % 2;
            f->span(kAtom_mass)[row] = 1;
            const int pair = i / 2;
            f->span(kAtom_x)[row] = 2 + 3 * pair + i % 2;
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
    // A restarted stream must retain the high bits of its step offset.
    constexpr BigInt origin = (BigInt{1} << 32) + 17;
    cpu::PairDpd host_pair{amplitudes, 0.1, 300, 2.5, 0.005};
    cuda::PairDpd device_pair{amplitudes, 0.1, 300, 2.5, 0.005};
    host_pair.set_step(origin);
    device_pair.set_step(origin);
    host.set_evaluator(std::move(host_pair));
    device.set_evaluator(std::move(device_pair));
    host.build();
    device.build();
    host.run(a);
    device.run(b);
    check_by_tag(a, b);
}
