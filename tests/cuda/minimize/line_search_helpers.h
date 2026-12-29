/// @file tests/cuda/minimize/line_search_helpers.h
/// @brief What `cuda::minimizer::CG` and `LBFGS` promise about their shared
///        line search, tested on each of them.
#pragma once

#include <cstddef>
#include <string>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/iteration_status.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"
#include "cuda/minimize/image_flag_helpers.h"

namespace atv_test::minimize
{

/// A simple cubic crystal pressed to 0.95 sigma, every atom off its site: large
/// forces that a step of fixed size does not survive.
inline ATV::cpu::Frame compressed_crystal()
{
    using namespace ATV;
    constexpr int side = 8;
    constexpr double a = 0.95;
    cpu::Frame frame(side * side * side);
    frame.box = cpu::Box::cubic(side * a);
    for (int i = 0; i < side * side * side; ++i)
    {
        const int cell[3] = {i / (side * side), i / side % side, i % side};
        double at[3];
        for (int c = 0; c < 3; ++c)
            at[c] = (cell[c] + 0.5) * a + 0.02 * (((i + 1) * (7 + 6 * c)) % 11 - 5) / 5.0;
        frame.span(kAtom_x)[i] = at[0];
        frame.span(kAtom_y)[i] = at[1];
        frame.span(kAtom_z)[i] = at[2];
        frame.span(kAtom_mass)[i] = 1;
        frame.span(kAtom_type)[i] = 0;
        frame.span(kAtom_tag)[i] = i + 1;
    }
    return frame;
}

/// @brief The default constructors of both backends take the same steps from a
///        start that needs rejected trials.
template <class Cpu, class Cuda, class CpuMode, class CudaMode>
void expect_follows_cpu(CpuMode cpu_mode, CudaMode cuda_mode)
{
    using namespace ATV;
    constexpr int steps = 12;
    auto expected = compressed_crystal();
    auto actual = compressed_crystal();
    Cpu reference;
    reference.set_line_search(cpu_mode);
    {
        cpu::minimizer::Minimize min;
        min.set_optimizer_ref(reference);
        min.set_neighbor(cpu::md::NeighborList<>{2.5});
        min.set_evaluator(cpu::PairLJCut{1.0, 1.0, 2.5});
        min.build();
        ASSERT_EQ(min.run(expected, steps), steps);
    }
    Cuda optimizer;
    optimizer.set_line_search(cuda_mode);
    cuda::minimizer::Minimize min;
    min.set_optimizer_ref(optimizer);
    min.set_neighbor(cuda::NeighborList{2.5});
    min.set_evaluator(cuda::PairLJCut{1.0, 1.0, 2.5});
    min.build();
    ASSERT_EQ(min.run(actual, steps), steps);

    ASSERT_EQ(optimizer.trace().size(), reference.trace().size());
    for (std::size_t s = 0; s < reference.trace().size(); ++s)
    {
        SCOPED_TRACE(s);
        const auto& want = reference.trace()[s];
        const auto& got = optimizer.trace()[s];
        // The crystal is unstable, so a rounding error grows with every step;
        // float follows only the first ones.
        constexpr std::size_t followed = std::is_same_v<cuda::force_t, float> ? 4 : steps;
        if (s < followed)
        {
            EXPECT_NEAR(got.energy, want.energy,
                        atv_test::tolerance<cuda::force_t>(1e-8, 64.0) * std::abs(want.energy));
            EXPECT_NEAR(got.max_displacement, want.max_displacement, atv_test::tolerance<cuda::force_t>(1e-7, 1e4));
        }
        if (s > 0)
            EXPECT_LT(got.energy, optimizer.trace()[s - 1].energy);
    }
}

/// @brief No trial lowers the energy: the atom returns to its origin and the
///        loop is asked to stop, without an exception.
template <class Optimizer>
void expect_stops_at_origin(const std::string& reason)
{
    using namespace ATV;
    auto host = edge_atom(9.95);
    EdgeDevice dev(host);
    IterationStatus status;
    dev.context.loop.status = &status;
    Optimizer optimizer;
    optimizer.build({dev.context, dev.frame});
    optimizer.launch(dev.at(minimizer::Phase::search_direction));
    int trials = 0;
    dev.context.opt.reeval_forces = [&] {
        ++trials;
        EXPECT_TRUE(dev.context.exec.trial_evaluation);
        dev.set_energy(1.0e3);
    };
    optimizer.launch(dev.at(minimizer::Phase::line_search));
    EXPECT_FALSE(dev.context.exec.trial_evaluation);
    EXPECT_GT(trials, 1);
    optimizer.launch(dev.at(minimizer::Phase::convergence_check));
    EXPECT_TRUE(status.stop_requested);
    EXPECT_FALSE(status.converged);
    EXPECT_EQ(status.reason, reason);
    dev.retrieve(host);
    optimizer.destroy({dev.context, dev.frame});
    EXPECT_EQ(host.span(kAtom_image)(0, 0), 127);
    EXPECT_NEAR(host.span(kAtom_x)[0], 9.95, kImageTol);
}

} // namespace atv_test::minimize
