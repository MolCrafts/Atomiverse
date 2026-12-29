/// @file benchmarks/perf/components/cpu.h
/// @brief The CPU names that host.h builds its runs from.
#pragma once

#include "../core/perf.h"
#include "atomiverse/cpu/component/integrator.h"
#include "atomiverse/cpu/component/neighbor_protocol.h"
#include "atomiverse/cpu/component/optimizer.h"
#include "atomiverse/cpu/component/potential.h"
#include "atomiverse/cpu/dynamics/md.h"
#include "atomiverse/cpu/dynamics/velocity_verlet.h"
#include "atomiverse/cpu/longrange/kspace.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/neighbor/neighbor_list.h"
#include "atomiverse/cpu/potentials/coul_long.h"
#include "atomiverse/cpu/potentials/pair_lj_cut.h"

namespace atv_perf::component
{
struct Cpu
{
    static constexpr Backend kBackend = Backend::cpu;
    using Component = ATV::cpu::Component;
    using Potential = ATV::cpu::Potential;
    using NeighborConsumer = ATV::cpu::NeighborConsumer;
    using Integrator = ATV::cpu::Integrator;
    using Optimizer = ATV::cpu::Optimizer;
    using MD = ATV::cpu::md::MD;
    using Minimize = ATV::cpu::minimizer::Minimize;
    using ForceConverged = ATV::cpu::ForceConverged;
    using NeighborList = ATV::cpu::NeighborList<>;
    using VelocityVerlet = ATV::cpu::md::VelocityVerlet;
    using PairLJCut = ATV::cpu::PairLJCut;
    using KSpace = ATV::cpu::KSpace;
    using CoulLong = ATV::cpu::CoulLong;
};
} // namespace atv_perf::component
