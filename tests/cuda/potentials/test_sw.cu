#include "atomiverse/cpu/evaluate/evaluate.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/sw.h"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/evaluate/evaluate.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/sw.cuh"
#include "cuda/precision_helpers.h"
#include <gtest/gtest.h>

// NOLINTNEXTLINE(readability-function-cognitive-complexity): one comparison over every frame and mode.
TEST(StillingerWeber, LaunchMatchesCpuAcrossImagesAndLongRows)
{
    using namespace ATV;
    const cpu::SWPotential si{molrs::Element::Si, "stillinger-weber"};
    for (bool gan : {false, true})
    {
        for (bool full : {false, true})
        {
            auto host = gan ? cpu::StillingerWeber{"GaN", full} : cpu::StillingerWeber{si, full};
            auto gpu = gan ? ATV::cuda::StillingerWeber{"GaN", full} : ATV::cuda::StillingerWeber{si, full};
            cpu::Evaluate a;
            ATV::cuda::Evaluate b;
            a.set_units("metal");
            b.set_units("metal");
            a.set_neighbor(cpu::md::NeighborList<>{host.neighbor_cutoff(), .3});
            b.set_neighbor(ATV::cuda::NeighborList{gpu.neighbor_cutoff(), .3});
            a.set_evaluator_ref(host);
            b.set_evaluator_ref(gpu);
            a.build();
            b.build();
            const int n = gan ? 40 : 2;
            cpu::Frame left(n);
            cpu::Frame right(n);
            auto h = gan ? Mat3::diagonal(5, 5, 5) : Mat3::diagonal(3.1, 3.2, 3.3);
            h(0, 1) = .41;
            h(0, 2) = .22;
            h(1, 2) = .31;
            // Compare forces at identical stored positions. In the dense GaN
            // cell, coordinate rounding changes nearly cancelling leg forces.
            using Position = ATV::cuda::pos_t;
            for (auto* f : {&left, &right})
            {
                f->box = cpu::Box(h);
                for (int i = 0; i < n; ++i)
                {
                    f->span(kAtom_type)[i] = 0;
                    f->span(kAtom_mass)[i] = 1;
                    f->span(kAtom_tag)[i] = n - i;
                    f->span(kAtom_atomic_number)[i] = gan ? (i % 3 ? 31 : 7) : 14;
                    f->span(kAtom_x)[i] = static_cast<Position>(gan ? .8 + 1.1 * (i % 4) + .003 * i : .7 + 1.5 * i);
                    f->span(kAtom_y)[i] = static_cast<Position>(gan ? .6 + 1.1 * (i / 4 % 4) + .005 * i : .6 + 1.3 * i);
                    const int layer = i / 16;
                    f->span(kAtom_z)[i] = static_cast<Position>(gan ? .4 + 1.4 * layer + .007 * i : .5 + 1.6 * i);
                }
            }
            a.run(left);
            auto check = [](double x, double y) {
                const double tol = std::abs(x) <= 1e-12 ? 1e-11 : 1e-9 * std::abs(x);
                EXPECT_NEAR(x, y, atv_test::tolerance<ATV::cuda::pos_t>(tol, 128 * std::max(1., std::abs(x))));
            };
            // Evaluate always requests energy. Exercise MD's independent
            // tally flags on the same silicon images with a single launch.
            if (!gan && full)
            {
                for (bool energy : {false, true})
                {
                    auto result = right;
                    ATV::cuda::Backend backend;
                    backend.init();
                    backend.materialize(result);
                    auto& runtime = backend.context();
                    runtime.units = ATV::units::from_style("metal");
                    auto& frame = backend.frame();
                    ATV::cuda::NeighborList list{si.cutoff(), .3};
                    ATV::cuda::StillingerWeber style{si};
                    list.build({runtime, frame});
                    style.build({runtime, frame});
                    list.launch({runtime, frame, 0, 0});
                    ATV::cuda::LaunchContext ctx{runtime, frame, 0, 0};
                    ctx.energy_requested = energy;
                    ctx.stress_requested = !energy;
                    style.launch(ctx);
                    backend.retrieve(result);
                    style.on_retrieve({runtime, frame});
                    style.destroy({runtime, frame});
                    list.destroy({runtime, frame});
                    backend.shutdown();
                    check(energy ? left.meta.get(kEnergyPair) : 0, result.meta.get(kEnergyPair));
                    for (int d = 0; d < 6; ++d)
                        check(energy ? 0 : left.meta.get(kStress)[d], result.meta.get(kStress)[d]);
                }
            }
            b.run(right);
            check(left.meta.get(kEnergy), right.meta.get(kEnergy));
            check(left.meta.get(kEnergyPair), right.meta.get(kEnergyPair));
            for (int d = 0; d < 6; ++d)
                check(left.meta.get(kStress)[d], right.meta.get(kStress)[d]);
            for (int i = 0; i < n; ++i)
            {
                int j = 0;
                while (j < n && left.span(kAtom_tag)[i] != right.span(kAtom_tag)[j])
                    ++j;
                ASSERT_LT(j, n);
                for (auto key : {kAtom_fx, kAtom_fy, kAtom_fz})
                    check(left.span(key)[i], right.span(key)[j]);
            }
        }
    }
}
