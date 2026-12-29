/// @file tests/cuda/minimize/test_lbfgs.cu
/// @brief Unit tests of `cuda::minimizer::LBFGS` (cuda/minimize/lbfgs.cuh):
///        its default line search against the CPU one, the end of a search that
///        finds no lower energy, a trial force fault, and the image bookkeeping
///        of a step and of a rejected or exhausted search.
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/iteration_status.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/minimize/lbfgs.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "cuda/minimize/image_flag_helpers.h"
#include "cuda/minimize/line_search_helpers.h"

using namespace ATV;
using atv_test::minimize::edge_atom;
using atv_test::minimize::EdgeDevice;
using atv_test::minimize::kImageTol;
using atv_test::minimize::unwrapped_x;
using cuda::minimizer::LineSearchMode;

// ── Line search ────────────────────────────────────────────────────────────

TEST(LBFGS, LaunchFollowsCpuSearchFromCompressedCrystal)
{
    atv_test::minimize::expect_follows_cpu<cpu::minimizer::LBFGS, cuda::minimizer::LBFGS>(
        cpu::minimizer::LineSearchMode::StrongWolfe, LineSearchMode::StrongWolfe);
    atv_test::minimize::expect_follows_cpu<cpu::minimizer::LBFGS, cuda::minimizer::LBFGS>(
        cpu::minimizer::LineSearchMode::Armijo, LineSearchMode::Armijo);
}

TEST(LBFGS, LaunchStopsAtOriginWhenLineSearchFails)
{
    atv_test::minimize::expect_stops_at_origin<cuda::minimizer::LBFGS>("lbfgs_line_search_failed");
}

TEST(LBFGS, LaunchThrowsTrialForceFaultAndRestoresOrigin)
{
    auto host = edge_atom(9.95);
    EdgeDevice dev(host);
    cuda::minimizer::LBFGS optimizer;
    optimizer.build({dev.context, dev.frame});
    optimizer.launch(dev.at(minimizer::Phase::search_direction));
    dev.context.opt.reeval_forces = [&] {
        cuda::ForceFault fault{};
        fault.kinds = cuda::ForceFault::kConversion;
        fault.row = 0;
        ATV_CUDA_CHECK(cudaMemcpy(dev.frame.force_fault, &fault, sizeof(fault), cudaMemcpyHostToDevice));
    };
    optimizer.launch(dev.at(minimizer::Phase::line_search));
    EXPECT_THROW(optimizer.launch(dev.at(minimizer::Phase::convergence_check)), std::runtime_error);
    // The retrieve would rethrow the recorded fault; read x directly.
    cuda::pos_t x = 0;
    ATV_CUDA_CHECK(cudaMemcpy(&x, dev.frame.atoms.x, sizeof(x), cudaMemcpyDeviceToHost));
    EXPECT_NEAR(x, 9.95, kImageTol);
    optimizer.destroy({dev.context, dev.frame});
}

// ── Image bookkeeping ──────────────────────────────────────────────────────

TEST(LBFGS, LaunchWrapsAtomAndCountsImageCrossing)
{
    // Max-displacement cap: α = min(α0, 0.1 / max|d|) = 0.1 Å.
    cuda::minimizer::LBFGS optimizer(5, 1.0);
    optimizer.set_line_search(LineSearchMode::Fixed);
    atv_test::minimize::expect_step_counts_crossing(std::move(optimizer), 0.1);
}

// The first trial (0.1 Å, half of the displacement cap) crosses +x and is
// rejected. The bisected trial (0.05 Å) stays inside, so its image must be the
// ORIGIN's, not the rejected trial's.
TEST(LBFGS, LaunchRestoresImageOfRejectedTrial)
{
    cpu::Frame host = edge_atom(9.93);
    const double u0 = unwrapped_x(host);
    {
        EdgeDevice dev(host);
        cuda::minimizer::LBFGS lbfgs;
        lbfgs.build({dev.context, dev.frame});
        lbfgs.launch(dev.at(minimizer::Phase::search_direction));
        int trials = 0;
        dev.context.opt.reeval_forces = [&] {
            // Reject the first trial (energy rises), accept the second.
            dev.set_energy(++trials == 1 ? 1.0e3 : -1.0e3);
            dev.set_force(0.0);
        };
        lbfgs.launch(dev.at(minimizer::Phase::line_search));
        EXPECT_EQ(trials, 2);
        dev.retrieve(host);
        lbfgs.destroy({dev.context, dev.frame});
    }
    EXPECT_EQ(host.span(kAtom_image)(0, 0), 127);
    EXPECT_EQ(host.span(kAtom_image)(0, 1), -3);
    EXPECT_NEAR(host.span(kAtom_x)[0], 9.98, kImageTol);
    EXPECT_NEAR(unwrapped_x(host), u0 + 0.05, kImageTol);
}

// ── Bounded submission ─────────────────────────────────────────────────────

namespace
{
enum class TrialCase
{
    Exhaust,
    BadOrigin,
    Fault,
    AcceptSecond
};

__global__ void simulate_trial(const int* enabled, SystemScalars* scalars, cuda::fixed_t* force,
                               cuda::ForceFault* fault, TrialCase kind, int index)
{
    if (!*enabled)
        return;
    cuda::encode_force(index == 1 ? 0.0 : 17.0, *force);
    scalars->stress[0] = 12 + index;
    scalars->energy = kind == TrialCase::AcceptSecond && index == 1 ? -1.0 : 100.0;
    if (kind == TrialCase::Fault)
    {
        fault->kinds = cuda::ForceFault::kConversion;
        fault->row = 0;
    }
}

/// Device control of a bounded submission around one atom.
struct Resident
{
    cuda::minimizer::internal::State state;
    cuda::minimizer::internal::Batch batch;
    explicit Resident(EdgeDevice& dev)
    {
        ATV_CUDA_CHECK(cudaMalloc(&batch.device, sizeof(state)));
        ATV_CUDA_CHECK(cudaMemcpy(batch.device, &state, sizeof(state), cudaMemcpyHostToDevice));
        dev.context.opt.batch = &batch;
        dev.context.opt.enabled = &batch.device->enabled;
    }
    void read() { ATV_CUDA_CHECK(cudaMemcpy(&state, batch.device, sizeof(state), cudaMemcpyDeviceToHost)); }
};
} // namespace

TEST(LBFGS, LaunchResidentKeepsForcesOfAcceptedTrialOrReturnsToOrigin)
{
    for (auto kind : {TrialCase::Exhaust, TrialCase::BadOrigin, TrialCase::Fault, TrialCase::AcceptSecond})
    {
        SCOPED_TRACE(static_cast<int>(kind));
        auto host = edge_atom(9.95);
        EdgeDevice dev(host);
        dev.set_energy(kind == TrialCase::BadOrigin ? NAN : 0.0);
        auto& f = dev.frame;
        Resident run(dev);
        cuda::minimizer::LBFGS opt(5, 1, 3);
        opt.build({dev.context, f});
        opt.launch(dev.at(minimizer::Phase::search_direction));
        int index = 0;
        dev.context.opt.reeval_forces = [&] {
            simulate_trial<<<1, 1>>>(dev.context.opt.enabled, f.scalars, f.atoms.fx, f.force_fault, kind, index++);
        };
        opt.launch(dev.at(minimizer::Phase::line_search));
        EXPECT_FALSE(dev.context.exec.trial_evaluation);
        run.read();
        SystemScalars scalars{};
        cuda::pos_t x{};
        ImageInt image{};
        ATV_CUDA_CHECK(cudaMemcpy(&scalars, f.scalars, sizeof(scalars), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(&x, f.atoms.x, sizeof(x), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(&image, f.atoms.image, sizeof(image), cudaMemcpyDeviceToHost));
        const bool failed = kind == TrialCase::BadOrigin || kind == TrialCase::Fault;
        EXPECT_EQ(run.state.failure != 0, failed);
        EXPECT_EQ(run.state.search_exhausted, kind == TrialCase::Exhaust);
        if (failed)
            EXPECT_THROW(cuda::minimizer::internal::throw_line_failure(run.state.failure, f), std::runtime_error);
        if (kind == TrialCase::AcceptSecond)
        {
            // The force phase that follows is skipped: trial two stands.
            EXPECT_TRUE(run.state.forces_current);
            EXPECT_EQ(run.state.enabled, 0);
            EXPECT_EQ(scalars.energy, -1);
            EXPECT_EQ(scalars.stress[0], 13);
            EXPECT_NEAR(x + 10. * image, 1280., kImageTol);
            opt.launch(dev.at(minimizer::Phase::convergence_check));
            run.read();
            EXPECT_EQ(run.state.enabled, 1);
            EXPECT_FALSE(run.state.forces_current);
        }
        else
        {
            // An exhausted search evaluates the origin again.
            EXPECT_EQ(run.state.enabled, kind == TrialCase::Exhaust ? 1 : 0);
            EXPECT_EQ(image, 127);
            EXPECT_NEAR(x, 9.95, kImageTol);
        }
        opt.destroy({dev.context, f});
    }
}

TEST(LBFGS, LaunchHoldsRoundoffStartForTwoMeasurements)
{
    struct Case
    {
        double force, energy;
        bool hold;
    };
    // The hold covers the roundoff of the force type: the same multiple of
    // its epsilon in every precision (1 in FP64).
    constexpr double unit = std::numeric_limits<cuda::force_t>::epsilon() / std::numeric_limits<double>::epsilon();
    for (const auto c : {Case{unit * 1e-14, -1, true}, Case{unit * 1e-14, 0, false}, Case{unit * 1e-13, -1, false},
                         Case{2e-5, -1, false}})
    {
        SCOPED_TRACE(c.force);
        auto host = edge_atom(9.95);
        EdgeDevice dev(host);
        dev.set_energy(c.energy);
        dev.set_force(c.force);
        Resident run(dev);
        cuda::minimizer::LBFGS opt(5, 1, 1);
        opt.build({dev.context, dev.frame});
        // An active trial faults, which exposes it even if the coordinates
        // round back to the origin.
        dev.context.opt.reeval_forces = [&] {
            simulate_trial<<<1, 1>>>(dev.context.opt.enabled, dev.frame.scalars, dev.frame.atoms.fx,
                                     dev.frame.force_fault, TrialCase::Fault, 0);
        };
        for (int start = 0; start < (c.hold ? 3 : 1); ++start)
        {
            opt.launch(dev.at(minimizer::Phase::search_direction));
            opt.launch(dev.at(minimizer::Phase::line_search));
            run.read();
            const bool held = c.hold && start < 2;
            EXPECT_EQ(run.state.failure == 0, held);
            EXPECT_EQ(run.state.forces_current, held);
            opt.launch(dev.at(minimizer::Phase::convergence_check));
        }
        opt.destroy({dev.context, dev.frame});
    }
}
