#pragma once
#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cuda/open_space_helpers.h"
#include "cuda/precision_helpers.h"
#include <gtest/gtest.h>

namespace atv_test
{
template <class Host, class Device>
void check_obc()
{
    using namespace ATV;
    using Mode = Host::Mode;
    for (auto mode : {Mode::NoCutoff, Mode::CutoffPeriodic, Mode::CutoffNonPeriodic})
    {
        const double cutoff = mode == Mode::NoCutoff ? 0 : 6;
        Host host({1.5, 1.7}, {0.8, 0.9}, mode, cutoff);
        Device device({1.5, 1.7}, {0.8, 0.9}, mode, cutoff);
        cpu::Evaluate cpu_eval;
        ATV::cuda::Evaluate gpu_eval;
        cpu_eval.set_units("real");
        gpu_eval.set_units("real");
        cpu_eval.set_neighbor(cpu::NeighborList<>{cutoff > 0 ? cutoff : 15., 0.5});
        if (cutoff > 0)
        {
            gpu_eval.set_neighbor(ATV::cuda::NeighborList{cutoff, 0.5});
        }
        cpu_eval.set_evaluator_ref(host);
        gpu_eval.set_evaluator_ref(device);
        cpu_eval.build();
        gpu_eval.build();
        cpu::Frame a(3);
        cpu::Frame b(3);
        for (auto* f : {&a, &b})
        {
            f->box = cpu::Box::cubic(16);
            for (int i = 0; i < 3; ++i)
            {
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
            EXPECT_NEAR(x, y, std::abs(x) * atv_test::tolerance<ATV::cuda::force_t>(1e-9, 128));
        };
        check(host.polar_energy(), device.polar_energy());
        check(host.ace_energy(), device.ace_energy());
        check(a.meta.get(kEnergy), b.meta.get(kEnergy));
        check(a.meta.get(kEnergyPair), b.meta.get(kEnergyPair));
        for (int d = 0; d < 6; ++d)
            check(a.meta.get(kStress)[d], b.meta.get(kStress)[d]);
        ASSERT_EQ(device.born_radii().size(), 3);
        ASSERT_EQ(device.radius_tags().size(), 3);
        for (int i = 0; i < 3; ++i)
        {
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

/// The molecule stands in open space in both modes without periodic images.
template <class Device>
void check_obc_across_face()
{
    using Mode = Device::Mode;
    for (auto mode : {Mode::NoCutoff, Mode::CutoffNonPeriodic})
    {
        check_molecule_across_face([&](ATV::cuda::Evaluate& eval) {
            const double cutoff = mode == Mode::NoCutoff ? 0 : 6;
            if (cutoff > 0)
                eval.set_neighbor(ATV::cuda::NeighborList{cutoff, 0.5});
            eval.set_evaluator(Device({1.5, 1.2}, {0.85, 0.85}, mode, cutoff));
        });
    }
}
} // namespace atv_test
