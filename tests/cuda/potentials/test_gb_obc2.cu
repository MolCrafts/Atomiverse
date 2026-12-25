#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/gb_obc2.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/gb_obc2.cuh"
#include "cuda/precision_helpers.h"
#include <gtest/gtest.h>

TEST(GbObc2, LaunchMatchesCpu) {
    using namespace ATV;
    using Host = cpu::GbObc2;
    using Device = ATV::cuda::GbObc2;
    for (auto mode : {Host::Mode::NoCutoff, Host::Mode::CutoffPeriodic,
                      Host::Mode::CutoffNonPeriodic}) {
        const double cutoff = mode == Host::Mode::NoCutoff ? 0 : 6;
        Host host({1.5, 1.7}, {0.8, 0.9}, mode, cutoff);
        Device device({1.5, 1.7}, {0.8, 0.9}, static_cast<Device::Mode>(mode),
                      cutoff);
        cpu::Evaluate cpu_eval;
        ATV::cuda::Evaluate gpu_eval;
        cpu_eval.set_units("real");
        gpu_eval.set_units("real");
        if (cutoff) {
            cpu_eval.set_neighbor(cpu::md::NeighborList<>{cutoff, 0.5});
            gpu_eval.set_neighbor(ATV::cuda::NeighborList{cutoff, 0.5});
        }
        cpu_eval.set_evaluator_ref(host);
        gpu_eval.set_evaluator_ref(device);
        cpu_eval.build();
        gpu_eval.build();
        cpu::Frame a(3), b(3);
        for (auto* f : {&a, &b}) {
            f->box = cpu::Box::cubic(16);
            for (int i = 0; i < 3; ++i) {
                f->span(kAtom_type)[i] = i % 2;
                f->span(kAtom_tag)[i] = 3 - i;
                f->span(kAtom_mass)[i] = 12;
                f->span(kAtom_charge)[i] = i ? 0.25 : -0.5;
                f->span(kAtom_x)[i] = i == 2 ? 15 : 1 + 2 * i;
                f->span(kAtom_y)[i] = 2 + 0.75 * i;
                f->span(kAtom_z)[i] = 4 - 0.5 * i;
            }
            f->clear_tag_index();
            f->rebuild_tag_index(0, 3);
            f->add_bond(3, 2, 0);
        }
        cpu_eval.run(a);
        gpu_eval.run(b);
        auto check = [](double x, double y) {
            EXPECT_NEAR(
                x, y,
                std::abs(x)
                    * atv_test::tolerance<ATV::cuda::force_t>(1e-9, 128));
        };
        check(host.polar_energy(), device.polar_energy());
        check(host.ace_energy(), device.ace_energy());
        check(a.meta.get(kEnergy), b.meta.get(kEnergy));
        check(a.meta.get(kEnergyPair), b.meta.get(kEnergyPair));
        for (int d = 0; d < 6; ++d)
            check(a.meta.get(kStress)[d], b.meta.get(kStress)[d]);
        ASSERT_EQ(device.born_radii().size(), 3);
        ASSERT_EQ(device.radius_tags().size(), 3);
        for (int i = 0; i < 3; ++i) {
            const std::size_t j = 3 - host.radius_tags()[i];
            const std::size_t row = 3 - a.span(kAtom_tag)[i];
            ASSERT_LT(j, 3u);
            ASSERT_LT(row, 3u);
            ASSERT_EQ(device.radius_tags()[j], host.radius_tags()[i]);
            check(host.born_radii()[i], device.born_radii()[j]);
            for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                check(a.span(key)[i], b.span(key)[row]);
        }
    }
}
