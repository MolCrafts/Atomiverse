/// @file tests/cuda/minimize/image_flag_helpers.h
/// @brief Shared set-up for the image-flag tests of the CUDA optimizers
///        (`SteepestDescent`, `CG`, `LBFGS`): a step wraps the atom with image
///        bookkeeping (LAMMPS Domain::pbc), so r + H·image follows the step.
#pragma once

#include <stdexcept>
#include <type_traits>

#include <gtest/gtest.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cuda/component/context.cuh"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/driver/termination.cuh"
#include "atomiverse/cuda/frame/precision.cuh"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "cuda/precision_helpers.h"

namespace atv_test::minimize {

inline constexpr double kL = 10.0;
// A drift and wrap each round two positions within a box of edge kL.
inline constexpr double kImageTol =
    atv_test::tolerance<ATV::cuda::pos_t>(1e-12, 4 * kL);

// One atom just inside +x with a pre-existing image count past int8 range,
// pushed out through +x by a unit force.
inline ATV::cpu::Frame edge_atom(double x0) {
    using namespace ATV;
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(kL);
    f.span(kAtom_x)[0] = x0;
    f.span(kAtom_y)[0] = 5.0;
    f.span(kAtom_z)[0] = 5.0;
    f.span(kAtom_mass)[0] = 1.0;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_image)(0, 0) = 127;
    f.span(kAtom_image)(0, 1) = -3;
    return f;
}

/// Device copy of a host frame with a unit +x force on atom 0.
struct EdgeDevice {
    ATV::cuda::Frame frame;
    ATV::cuda::Context context;
    ATV::cuda::Termination termination{std::vector<ATV::cuda::Criterion*>{}};
    explicit EdgeDevice(const ATV::cpu::Frame& host)
        : frame(ATV::cpu::to_cuda(host)) {
        context.loop.termination = &termination;
        termination.arm(nullptr);
        ATV::cuda::geom_t cell[9];
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                cell[3 * i + j] = host.box.cell()(i, j);
        context.host_box.assign_cell(cell);
        // Upload resets forces; set the unit +x force directly.
        ATV::cuda::fixed_t fx = 0;
        if (!ATV::cuda::encode_force(1.0, fx))
            throw std::logic_error("unit force not representable");
        ATV_CUDA_CHECK(cudaMemcpy(frame.atoms.fx, &fx, sizeof(fx),
                                  cudaMemcpyHostToDevice));
    }
    ~EdgeDevice() { ATV::cuda::destroy(frame); }
    void set_energy(double e) {
        ATV_CUDA_CHECK(cudaMemcpy(&frame.scalars->energy, &e, sizeof(e),
                                  cudaMemcpyHostToDevice));
    }
    ATV::cuda::LaunchContext at(ATV::minimizer::Phase phase) {
        return {context, frame, ATV::slot_of(phase), 0};
    }
    void retrieve(ATV::cpu::Frame& host) {
        ATV_CUDA_CHECK(cudaDeviceSynchronize());
        ATV::cuda::to_cpu(frame, host);
    }
};

inline double unwrapped_x(const ATV::cpu::Frame& f) {
    using namespace ATV;
    return f.span(kAtom_x)[0] + kL * f.span(kAtom_image)(0, 0);
}

inline void expect_crossed_once(const ATV::cpu::Frame& host,
                                double expected_unwrapped) {
    using namespace ATV;
    EXPECT_EQ(host.span(kAtom_image)(0, 0), 128);
    EXPECT_EQ(host.span(kAtom_image)(0, 1), -3);
    EXPECT_EQ(host.span(kAtom_image)(0, 2), 0);
    EXPECT_GE(host.span(kAtom_x)[0], 0.0);
    EXPECT_LT(host.span(kAtom_x)[0], kL);
    EXPECT_NEAR(unwrapped_x(host), expected_unwrapped, kImageTol);
}

/// @brief One `search_direction` launch of `optimizer` on `edge_atom(9.95)`
///        moves the atom by `expected_dx` through +x: the wrapped position
///        stays in the cell and image x counts the crossing once.
template <class Optimizer>
void expect_step_counts_crossing(Optimizer optimizer, double expected_dx) {
    ATV::cpu::Frame host = edge_atom(9.95);
    const double u0 = unwrapped_x(host);
    {
        EdgeDevice dev(host);
        optimizer.build({dev.context, dev.frame});
        optimizer.launch(dev.at(ATV::minimizer::Phase::search_direction));
        dev.retrieve(host);
        optimizer.destroy({dev.context, dev.frame});
    }
    expect_crossed_once(host, u0 + expected_dx);
}

template <class Optimizer>
void expect_capturable(Optimizer optimizer) {
    auto host = edge_atom(9.95);
    EdgeDevice dev(host);
    cudaStream_t stream;
    ATV_CUDA_CHECK(cudaStreamCreate(&stream));
    dev.context.stream = stream;
    if constexpr (requires { optimizer.line_search(); }) {
        optimizer.line_search();
        dev.context.opt.backend = &dev;
        dev.context.opt.trial_loop =
            [](void* arg, int, const int*,
               ATV::cuda::OptimizationServices::Tail tail, void* owner) {
                auto& device = *static_cast<EdgeDevice*>(arg);
                auto stream = static_cast<cudaStream_t>(device.context.stream);
                ATV_CUDA_CHECK(cudaMemsetAsync(&device.frame.scalars->energy, 0,
                                               sizeof(double), stream));
                tail(owner, stream);
            };
    }
    optimizer.build({dev.context, dev.frame});
    ATV_CUDA_CHECK(cudaDeviceSynchronize());
    cudaGraph_t graph;
    ATV_CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    optimizer.launch(dev.at(ATV::minimizer::Phase::search_direction));
    if constexpr (requires { optimizer.line_search(); })
        optimizer.launch(dev.at(ATV::minimizer::Phase::line_search));
    optimizer.launch(dev.at(ATV::minimizer::Phase::convergence_check));
    ATV_CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t executable;
    ATV_CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    ATV_CUDA_CHECK(cudaGraphLaunch(executable, stream));
    ATV_CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    optimizer.destroy({dev.context, dev.frame});
    cudaStreamDestroy(stream);
}
template <class Optimizer>
void expect_frozen(Optimizer optimizer) {
    auto host = edge_atom(9.95);
    EdgeDevice dev(host);
    optimizer.build({dev.context, dev.frame});
    ATV::cuda::Termination::Record record{};
    record.state = ATV::cuda::Termination::stopped;
    ATV_CUDA_CHECK(cudaMemcpy(dev.termination.record(), &record, sizeof(record),
                              cudaMemcpyHostToDevice));
    optimizer.launch(dev.at(ATV::minimizer::Phase::search_direction));
    dev.retrieve(host);
    EXPECT_NEAR(host.span(ATV::kAtom_x)[0], 9.95, kImageTol);
    EXPECT_EQ(host.span(ATV::kAtom_image)(0, 0), 127);
    optimizer.destroy({dev.context, dev.frame});
}
} // namespace atv_test::minimize
