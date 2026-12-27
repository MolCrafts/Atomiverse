/// @file tests/cuda/minimize/test_lbfgs.cu
/// @brief Unit tests of `cuda::minimizer::LBFGS` (cuda/minimize/lbfgs.cuh):
///        the Armijo line search (the first trial against the prepared origin
///        energy, the exhausted budget, a nonfinite trial energy and a trial
///        force fault all restore the origin) and the image bookkeeping of a
///        step and of a rejected or exhausted search (LAMMPS Domain::pbc).
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/minimize/internal/batch.cuh"
#include "atomiverse/cuda/minimize/lbfgs.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "cuda/minimize/image_flag_helpers.h"

using namespace ATV;
using atv_test::minimize::edge_atom;
using atv_test::minimize::EdgeDevice;
using atv_test::minimize::kImageTol;
using atv_test::minimize::unwrapped_x;

namespace {

/// One atom with a downhill origin force, an L-BFGS line search after its
/// first direction, and a trial evaluation that `trial` fakes on the device.
/// Returns the line-search exception text ("" when none) and the atom's x.
template <class Trial>
std::pair<std::string, double> one_trial(Trial trial) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 1.0;
    frame.meta.get(kEnergy) = 100.0;
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    double* d_force = nullptr;
    EXPECT_EQ(cudaMalloc(&d_force, 3 * sizeof(double)), cudaSuccess);
    const double force[3] = {1.0, 0.0, 0.0};
    EXPECT_EQ(cudaMemcpy(d_force, force, sizeof(force), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto& ctx = backend.context();
    auto& device = backend.frame();
    cuda::store_forces(device, d_force, d_force + 1, d_force + 2, 1,
                       ctx.stream);
    cuda::minimizer::LBFGS optimizer(5, .01, 3);
    optimizer.line_search();
    optimizer.build({ctx, device});
    optimizer.launch(
        {ctx, device, slot_of(minimizer::Phase::search_direction), 0});
    ctx.opt.reeval_forces = [&] { trial(device, ctx); };
    std::string what;
    try {
        optimizer.launch(
            {ctx, device, slot_of(minimizer::Phase::line_search), 0});
    } catch (const std::runtime_error& e) {
        what = e.what();
    }
    backend.sync();
    // The retrieve would rethrow a recorded fault; read x directly.
    cuda::pos_t x = 0;
    EXPECT_EQ(cudaMemcpy(&x, device.atoms.x, sizeof(x), cudaMemcpyDeviceToHost),
              cudaSuccess);
    optimizer.destroy({ctx, device});
    cudaFree(d_force);
    backend.shutdown();
    return {what, x};
}

} // namespace

// ── Armijo line search ─────────────────────────────────────────────────────

TEST(LBFGS, LaunchLineSearchComparesFirstTrialWithPreparedOriginEnergy) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 1.0;
    frame.span(kAtom_fx)[0] = 1.0;
    frame.span(kAtom_mass)[0] = 1.0;
    frame.meta.get(kEnergy) = 100.0;
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    // materialize zeroes device forces; the origin force goes on explicitly.
    double* d_force = nullptr;
    ASSERT_EQ(cudaMalloc(&d_force, 3 * sizeof(double)), cudaSuccess);
    const double host_force[3] = {1.0, 0.0, 0.0};
    ASSERT_EQ(cudaMemcpy(d_force, host_force, sizeof(host_force),
                         cudaMemcpyHostToDevice),
              cudaSuccess);
    cuda::store_forces(backend.frame(), d_force, d_force + 1, d_force + 2, 1,
                       backend.context().stream);
    cuda::minimizer::LBFGS optimizer;
    optimizer.line_search();
    optimizer.build({backend.context(), backend.frame()});
    auto& ctx = backend.context();
    auto& device = backend.frame();
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    optimizer.launch(
        {ctx, device, slot_of(minimizer::Phase::search_direction), 0});
    // A downhill trial from E=100 to E=99 must be accepted. Comparing E=99
    // against a fictitious origin E=0 would instead contract the first move.
    const double trial_energy = 99.0;
    ASSERT_EQ(cudaMemcpyAsync(&device.scalars->energy, &trial_energy,
                              sizeof(double), cudaMemcpyHostToDevice, stream),
              cudaSuccess);
    int trials = 0;
    ctx.opt.reeval_forces = [&] {
        ++trials;
        EXPECT_TRUE(ctx.exec.trial_evaluation);
    };
    optimizer.launch({ctx, device, slot_of(minimizer::Phase::line_search), 0});
    EXPECT_EQ(trials, 1);
    EXPECT_FALSE(ctx.exec.trial_evaluation);
    optimizer.launch(
        {ctx, device, slot_of(minimizer::Phase::convergence_check), 0});
    optimizer.launch(
        {ctx, device, slot_of(minimizer::Phase::search_direction), 1});
    backend.sync();
    backend.retrieve(frame);
    EXPECT_NEAR(frame.span(kAtom_x)[0], 1.02, 1e-7);
    optimizer.destroy({ctx, device});
    cudaFree(d_force);
    backend.shutdown();
}

TEST(LBFGS, LaunchLineSearchExhaustedBudgetRestoresOriginAndClearsTrialFlag) {
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 1.0;
    frame.meta.get(kEnergy) = 100.0;
    cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    double* d_force = nullptr;
    ASSERT_EQ(cudaMalloc(&d_force, 3 * sizeof(double)), cudaSuccess);
    const double force[3] = {1.0, 0.0, 0.0};
    ASSERT_EQ(cudaMemcpy(d_force, force, sizeof(force), cudaMemcpyHostToDevice),
              cudaSuccess);
    auto& ctx = backend.context();
    auto& device = backend.frame();
    cuda::store_forces(device, d_force, d_force + 1, d_force + 2, 1,
                       ctx.stream);
    cuda::minimizer::LBFGS optimizer(5, .01, 3);
    optimizer.line_search();
    optimizer.build({ctx, device});
    optimizer.launch(
        {ctx, device, slot_of(minimizer::Phase::search_direction), 0});
    int trials = 0;
    const double rejected_energy = 101.0;
    ctx.opt.reeval_forces = [&] {
        ++trials;
        EXPECT_TRUE(ctx.exec.trial_evaluation);
        EXPECT_EQ(cudaMemcpyAsync(&device.scalars->energy, &rejected_energy,
                                  sizeof(double), cudaMemcpyHostToDevice,
                                  static_cast<cudaStream_t>(ctx.stream)),
                  cudaSuccess);
    };
    EXPECT_THROW(optimizer.launch(
                     {ctx, device, slot_of(minimizer::Phase::line_search), 0}),
                 std::runtime_error);
    EXPECT_EQ(trials, 3);
    EXPECT_FALSE(ctx.exec.trial_evaluation);
    backend.sync();
    backend.retrieve(frame);
    EXPECT_DOUBLE_EQ(frame.span(kAtom_x)[0], 1.0);
    optimizer.destroy({ctx, device});
    cudaFree(d_force);
    backend.shutdown();
}

TEST(LBFGS, LaunchLineSearchRejectsNonfiniteTrialEnergyAndRestoresOrigin) {
    const auto [what, x] =
        one_trial([](cuda::Frame& device, cuda::Context& ctx) {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            EXPECT_EQ(cudaMemcpyAsync(&device.scalars->energy, &nan,
                                      sizeof(double), cudaMemcpyHostToDevice,
                                      static_cast<cudaStream_t>(ctx.stream)),
                      cudaSuccess);
        });
    EXPECT_NE(what.find("nonfinite trial energy"), std::string::npos) << what;
    EXPECT_DOUBLE_EQ(x, 1.0);
}

TEST(LBFGS, LaunchLineSearchThrowsTrialForceFaultAndRestoresOrigin) {
    // The device verdict sees the trial's fault; the host then reports it.
    const auto [what, x] =
        one_trial([](cuda::Frame& device, cuda::Context& ctx) {
            cuda::ForceFault fault{};
            fault.kinds = cuda::ForceFault::kConversion;
            fault.row = 0;
            EXPECT_EQ(cudaMemcpyAsync(device.force_fault, &fault, sizeof(fault),
                                      cudaMemcpyHostToDevice,
                                      static_cast<cudaStream_t>(ctx.stream)),
                      cudaSuccess);
        });
    EXPECT_NE(what.find("CUDA force fault"), std::string::npos) << what;
    EXPECT_DOUBLE_EQ(x, 1.0);
}

// ── Image bookkeeping ──────────────────────────────────────────────────────

TEST(LBFGS, LaunchWrapsAtomAndCountsImageCrossing) {
    // Max-displacement cap: α = min(α0, 0.1 / max|d|) = 0.1 Å.
    atv_test::minimize::expect_step_counts_crossing(
        ATV::cuda::minimizer::LBFGS(5, 1.0), 0.1);
}

// The first trial (α = 0.1) crosses +x and is rejected; the contracted trial
// (α = 0.05) stays inside, so its image must be the ORIGIN's, not the
// rejected trial's.
TEST(LBFGS, LaunchLineSearchRestoresImageOfRejectedTrial) {
    cpu::Frame host = edge_atom(9.93);
    const double u0 = unwrapped_x(host);
    {
        EdgeDevice dev(host);
        ATV::cuda::minimizer::LBFGS lbfgs(5, 1.0);
        lbfgs.line_search(1e-4, 0.5, 1e-6);
        lbfgs.build({dev.context, dev.frame});
        lbfgs.launch(dev.at(minimizer::Phase::search_direction));
        int trials = 0;
        dev.context.opt.reeval_forces = [&] {
            // Reject the first trial (energy rises), accept the second.
            dev.set_energy(++trials == 1 ? 1.0e3 : -1.0e3);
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

// An exhausted search restores the origin: position and image both.
TEST(LBFGS, LaunchLineSearchExhaustedBudgetRestoresOriginImage) {
    cpu::Frame host = edge_atom(9.95);
    {
        EdgeDevice dev(host);
        ATV::cuda::minimizer::LBFGS lbfgs(5, 1.0, /*max_ls=*/3);
        lbfgs.line_search(1e-4, 0.5, 1e-6);
        lbfgs.build({dev.context, dev.frame});
        lbfgs.launch(dev.at(minimizer::Phase::search_direction));
        dev.context.opt.reeval_forces = [&] { dev.set_energy(1.0e3); };
        EXPECT_THROW(lbfgs.launch(dev.at(minimizer::Phase::line_search)),
                     std::runtime_error);
        dev.retrieve(host);
        lbfgs.destroy({dev.context, dev.frame});
    }
    EXPECT_EQ(host.span(kAtom_image)(0, 0), 127);
    EXPECT_EQ(host.span(kAtom_image)(0, 1), -3);
    EXPECT_NEAR(host.span(kAtom_x)[0], 9.95, kImageTol);
}

namespace {
enum class TrialCase { Exhaust, BadOrigin, BadTrial, Fault, AcceptSecond };

__global__ void simulate_trial(const int* enabled, SystemScalars* scalars,
                               cuda::fixed_t* force, cuda::ForceFault* fault,
                               TrialCase kind, int index) {
    if (!*enabled)
        return;
    cuda::encode_force(17.0 + index, *force);
    scalars->stress[0] = 12 + index;
    scalars->energy =
        kind == TrialCase::BadTrial
            ? NAN
            : (kind == TrialCase::AcceptSecond && index == 1 ? -1.0 : 100.0);
    if (kind == TrialCase::Fault) {
        fault->kinds = cuda::ForceFault::kConversion;
        fault->row = 0;
    }
}
} // namespace

TEST(LBFGS, LaunchResidentTrialsFreezeAcceptanceOrRestoreExactOrigin) {
    namespace control = ATV::cuda::minimizer::internal;
    for (auto kind :
         {TrialCase::Exhaust, TrialCase::BadOrigin, TrialCase::BadTrial,
          TrialCase::Fault, TrialCase::AcceptSecond}) {
        SCOPED_TRACE(static_cast<int>(kind));
        auto host = edge_atom(9.95);
        EdgeDevice dev(host);
        dev.set_energy(kind == TrialCase::BadOrigin ? NAN : 0.0);
        auto& f = dev.frame;
        control::State state{};
        control::Batch batch;
        ATV_CUDA_CHECK(cudaMalloc(&batch.device, sizeof(state)));
        ATV_CUDA_CHECK(cudaMemcpy(batch.device, &state, sizeof(state),
                                  cudaMemcpyHostToDevice));
        dev.context.opt.batch = &batch;
        dev.context.opt.enabled = &batch.device->enabled;
        cuda::minimizer::LBFGS opt(5, 1, 3);
        opt.line_search();
        opt.build({dev.context, f});
        opt.launch(dev.at(minimizer::Phase::search_direction));
        int index = 0;
        dev.context.opt.reeval_forces = [&] {
            simulate_trial<<<1, 1>>>(dev.context.opt.enabled, f.scalars,
                                     f.atoms.fx, f.force_fault, kind, index++);
        };
        opt.launch(dev.at(minimizer::Phase::line_search));
        EXPECT_FALSE(dev.context.exec.trial_evaluation);
        SystemScalars scalars{};
        cuda::fixed_t word{};
        cuda::pos_t x{};
        ImageInt image{};
        ATV_CUDA_CHECK(cudaMemcpy(&state, batch.device, sizeof(state),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(&scalars, f.scalars, sizeof(scalars),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(&word, f.atoms.fx, sizeof(word),
                                  cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(
            cudaMemcpy(&x, f.atoms.x, sizeof(x), cudaMemcpyDeviceToHost));
        ATV_CUDA_CHECK(cudaMemcpy(&image, f.atoms.image, sizeof(image),
                                  cudaMemcpyDeviceToHost));
        if (kind == TrialCase::AcceptSecond) {
            EXPECT_EQ(state.failure, 0);
            EXPECT_EQ(state.enabled, 1);
            cuda::fixed_t accepted{};
            ASSERT_TRUE(cuda::encode_force(18., accepted));
            EXPECT_EQ(word, accepted);
            EXPECT_EQ(scalars.energy, -1);
            EXPECT_EQ(scalars.stress[0], 13);
            EXPECT_NEAR(x + 10. * image, 1280., kImageTol);
        } else {
            EXPECT_NE(state.failure, 0);
            EXPECT_EQ(state.enabled, 0);
            EXPECT_THROW(control::throw_line_failure(state.failure, f),
                         std::runtime_error);
            cuda::fixed_t unit{};
            ASSERT_TRUE(cuda::encode_force(1., unit));
            EXPECT_EQ(word, unit);
            EXPECT_EQ(scalars.stress[0], 0);
            if (kind == TrialCase::BadOrigin)
                EXPECT_TRUE(std::isnan(scalars.energy));
            else
                EXPECT_EQ(scalars.energy, 0);
            EXPECT_EQ(image, 127);
            EXPECT_NEAR(x, 9.95, kImageTol);
        }
        opt.destroy({dev.context, f});
    }
}

TEST(LBFGS, LaunchLimitsRoundoffHoldToTwoUnmovedMeasurements) {
    namespace control = ATV::cuda::minimizer::internal;
    struct Case {
        int completed;
        double displacement, force, energy;
        bool hold;
    };
    for (const auto c :
         {Case{0, 0, 1e-14, -1, true}, Case{1, 0, 1e-14, -1, true},
          Case{1, 0.1, 1e-14, -1, false}, Case{2, 0, 1e-14, -1, false},
          Case{0, 0, 1e-14, 0, false}, Case{0, 0, 1e-13, -1, false},
          Case{0, 0, 2e-5, -1, false}, Case{0, 0, 1e-14, NAN, false}}) {
        SCOPED_TRACE(c.completed);
        auto host = edge_atom(9.95);
        EdgeDevice dev(host);
        dev.set_energy(c.energy);
        auto& f = dev.frame;
        cuda::fixed_t force{};
        ASSERT_TRUE(cuda::encode_force(c.force, force));
        ATV_CUDA_CHECK(cudaMemcpy(f.atoms.fx, &force, sizeof(force),
                                  cudaMemcpyHostToDevice));
        control::State state{};
        state.completed = c.completed;
        state.metrics.max_displacement = c.displacement;
        control::Batch batch;
        ATV_CUDA_CHECK(cudaMalloc(&batch.device, sizeof(state)));
        ATV_CUDA_CHECK(cudaMemcpy(batch.device, &state, sizeof(state),
                                  cudaMemcpyHostToDevice));
        dev.context.opt.batch = &batch;
        dev.context.opt.enabled = &batch.device->enabled;
        cuda::minimizer::LBFGS opt(5, 1, 1);
        opt.line_search();
        opt.build({dev.context, f});
        opt.launch(dev.at(minimizer::Phase::search_direction));
        // Any active trial faults, exposing an accidental replay even if
        // the trial coordinates round back to the origin.
        dev.context.opt.reeval_forces = [&] {
            simulate_trial<<<1, 1>>>(dev.context.opt.enabled, f.scalars,
                                     f.atoms.fx, f.force_fault,
                                     TrialCase::Fault, 0);
        };
        opt.launch(dev.at(minimizer::Phase::line_search));
        ATV_CUDA_CHECK(cudaMemcpy(&state, batch.device, sizeof(state),
                                  cudaMemcpyDeviceToHost));
        // Reduced precision can encode a sub-tick input as exactly zero.
        const bool held = c.hold
                          || (std::isfinite(c.energy)
                              && cuda::decode_force<double>(force) == 0);
        EXPECT_EQ(state.failure == 0, held);
        EXPECT_EQ(state.enabled, int(held));
        ImageInt image{};
        ATV_CUDA_CHECK(cudaMemcpy(&image, f.atoms.image, sizeof(image),
                                  cudaMemcpyDeviceToHost));
        EXPECT_EQ(image, 127);
        opt.destroy({dev.context, f});
    }
}
