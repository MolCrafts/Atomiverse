/// @file benchmarks/perf/components/cuda.cuh
/// @brief The CUDA names that host.h builds its runs from.
#pragma once

#include "../core/perf.h"
#include "../md/twin_tolerance.cuh"
#include "atomiverse/cuda/component/integrator.cuh"
#include "atomiverse/cuda/component/neighbor_protocol.cuh"
#include "atomiverse/cuda/component/optimizer.cuh"
#include "atomiverse/cuda/component/potential.cuh"
#include "atomiverse/cuda/dynamics/md.cuh"
#include "atomiverse/cuda/dynamics/velocity_verlet.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "atomiverse/cuda/potentials/pair_lj_cut.cuh"

namespace atv_perf::component
{
struct Cuda
{
    static constexpr Backend kBackend = Backend::cuda;
    using Component = ATV::cuda::Component;
    using Potential = ATV::cuda::Potential;
    using NeighborConsumer = ATV::cuda::NeighborConsumer;
    using Integrator = ATV::cuda::Integrator;
    using Optimizer = ATV::cuda::Optimizer;
    using MD = ATV::cuda::md::MD;
    using Minimize = ATV::cuda::minimizer::Minimize;
    using ForceConverged = ATV::cuda::ForceConverged;
    using NeighborList = ATV::cuda::NeighborList;
    using VelocityVerlet = ATV::cuda::md::VelocityVerlet;
    using PairLJCut = ATV::cuda::PairLJCut;
    static double energy_rtol() { return twin::energy_rtol(); }
    static double force_rtol() { return twin::force_rtol(); }
};
} // namespace atv_perf::component
