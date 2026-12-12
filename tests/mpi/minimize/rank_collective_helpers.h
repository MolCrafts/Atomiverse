/// @file tests/mpi/minimize/rank_collective_helpers.h
/// @brief Multi-rank checks shared by the per-class optimizer tests
///        (test_cg.cpp, test_lbfgs.cpp, test_fire.cpp, test_cell_relax.cpp,
///        test_joint_cell_relax.cpp, test_anisotropic_cell_relax.cpp).
///
/// Each optimizer's `launch()` must take the same decision on every rank of a
/// spatial decomposition: a bad force, pressure or parameter on ONE rank
/// fails every rank before anything moves, and a cell step scales the owned
/// rows of every rank while leaving ghosts alone. Each check is written once
/// here and instantiated by the test of every class that implements it.
/// Serial counterparts live in tests/cpu/minimize/optimizer_test_helpers.h.
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>

#include <gtest/gtest.h>
#include <mpi.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/core/stage.h"
#include "atomiverse/core/verdict.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

namespace atv_test::minimize {

/// A Context on this rank whose DomainDecomposition borrows MPI_COMM_WORLD
/// as its cart_comm (released again on destruction).
struct WorldContext {
    ATV::cpu::Context context;
    ATV::cpu::md::mpi::DomainDecomposition dd;

    WorldContext() {
        MPI_Comm_rank(MPI_COMM_WORLD, &context.mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &context.mpi_size);
        dd.cart_comm = MPI_COMM_WORLD;
        context.md.dd = &dd;
    }
    ~WorldContext() { dd.cart_comm = MPI_COMM_NULL; }
    WorldContext(const WorldContext&) = delete;
    WorldContext& operator=(const WorldContext&) = delete;
};

/// @brief An infinite force on rank 0 alone makes the search-direction
///        launch throw on every rank, before any position moves.
template <class Optimizer>
void expect_one_bad_force_fails_every_rank() {
    using namespace ATV;
    WorldContext w;
    auto& context = w.context;
    Optimizer optimizer;
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(10);
    frame.span(kAtom_x)[0] = 7;
    frame.span(kAtom_fx)[0] =
        context.mpi_rank == 0 ? std::numeric_limits<double>::infinity() : 1.0;
    optimizer.build({context, frame});
    EXPECT_THROW(
        optimizer.launch(
            {context, frame, slot_of(minimizer::Phase::search_direction), 0}),
        std::runtime_error);
    EXPECT_EQ(frame.span(kAtom_x)[0], 7);
}

/// @brief A nonfinite stress or a zero bulk modulus on rank 0 alone makes
///        every phase of the cell step throw on every rank, with positions
///        and volume untouched.
template <class CellOptimizer>
void expect_one_bad_pressure_or_parameter_rejects_cell_step() {
    using namespace ATV;
    CellOptimizer joint;
    for (bool bad_pressure : {true, false}) {
        WorldContext w;
        auto& context = w.context;
        cpu::Frame frame(1);
        frame.box = cpu::Box::cubic(10);
        frame.span(kAtom_x)[0] = 2;
        frame.span(kAtom_fx)[0] = 1;
        joint.build({context, frame});
        joint.launch(
            {context, frame, slot_of(minimizer::Phase::search_direction), 0});
        if (context.mpi_rank == 0) {
            if (bad_pressure)
                frame.meta.get(kStress)[0] =
                    std::numeric_limits<double>::quiet_NaN();
            else
                joint.bulk_mod = 0;
        }
        for (auto phase :
             {minimizer::Phase::search_direction, minimizer::Phase::line_search,
              minimizer::Phase::convergence_check}) {
            EXPECT_THROW(joint.launch({context, frame, slot_of(phase), 0}),
                         std::runtime_error);
            EXPECT_EQ(frame.span(kAtom_x)[0], 2);
            EXPECT_EQ(frame.box.volume(), 1000);
        }
    }
}

/// @brief One cell step on an x slab per rank scales the owned row by 1.05,
///        leaves the (NaN-force) ghost row alone, requests a reneighbor,
///        recomputes the slab bounds and reports a global displacement.
template <class CellOptimizer>
void expect_cell_scaling_preserves_ghosts_and_invalidates_halo() {
    using namespace ATV;
    WorldContext w;
    auto& context = w.context;
    auto& dd = w.dd;
    CellOptimizer optimizer;
    dd.dims[0] = context.mpi_size;
    dd.coords[0] = context.mpi_rank;

    context.md.reneighbor = false;
    cpu::Frame frame(2);
    frame.set_nlocal(1);
    frame.set_nghost(1);
    frame.box = cpu::Box::cubic(10);
    dd.compute_sublo_subhi(frame.box);
    const double x = 10.0 * (context.mpi_rank + 0.5) / context.mpi_size;
    frame.span(kAtom_x)[0] = x;
    frame.span(kAtom_x)[1] = 91;
    frame.span(kAtom_fx)[1] = std::numeric_limits<double>::quiet_NaN();
    frame.meta.get(kStress)[0] = 3000;
    ConvergenceMetrics metrics;
    context.loop.metrics = &metrics;
    optimizer.build({context, frame});
    optimizer.launch(
        {context, frame, slot_of(minimizer::Phase::search_direction), 0});
    optimizer.launch(
        {context, frame, slot_of(minimizer::Phase::line_search), 0});
    optimizer.launch(
        {context, frame, slot_of(minimizer::Phase::convergence_check), 0});
    EXPECT_NEAR(frame.span(kAtom_x)[0], 1.05 * x, 1e-14);
    EXPECT_EQ(frame.span(kAtom_x)[1], 91);
    EXPECT_TRUE(context.md.reneighbor);
    EXPECT_NEAR(dd.sublo[0], double(context.mpi_rank) / context.mpi_size,
                1e-14);
    EXPECT_NEAR(dd.subhi[0], double(context.mpi_rank + 1) / context.mpi_size,
                1e-14);
    EXPECT_EQ(metrics.max_force, 0);
    EXPECT_NEAR(metrics.max_displacement,
                0.5 * (context.mpi_size - 0.5) / context.mpi_size, 1e-14);
    EXPECT_TRUE(metrics.has_displacement);
}

} // namespace atv_test::minimize
