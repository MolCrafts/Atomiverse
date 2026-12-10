/// @file tests/mpi/communication/test_reduce.cpp
/// @brief Multi-rank tests of `cpu::md::mpi::Reduce` (cadence of the batched
///        energy / kinetic / stress Allreduce).
///
/// Needs >= 2 ranks to tell a rank-local partial from the global sum; skips
/// at N=1.

#include <gtest/gtest.h>

#include <mpi.h>

#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/communication/reduce.h"
#include "atomiverse/cpu/component/component.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/frame/frame.h"

using namespace ATV;

namespace {

/// Rank r holds partials proportional to (r + 1); the global sum is
/// world (world + 1) / 2 times the unit partial. Reduce(5) borrows
/// MPI_COMM_WORLD as its cart_comm (Reduce needs no topology operations).
class ReduceSetup {
  public:
    ReduceSetup() : frame(0), reduce(5) {
        MPI_Comm_size(MPI_COMM_WORLD, &world);
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);
        dd.cart_comm = MPI_COMM_WORLD;
        context.mpi_size = world;
        context.md.dd = &dd;
        local = rank + 1.0;
        global = world * (world + 1.0) / 2.0;
    }

    void reset_partials() {
        frame.meta.get(kEnergy) = local;
        frame.meta.get(kKinetic) = 2.0 * local;
        for (int k = 0; k < 6; ++k) {
            frame.meta.get(kStress)[k] = (k + 1.0) * local;
            frame.meta.get(kStressKinetic)[k] = -(k + 1.0) * local;
        }
    }

    void expect_totals(double total) {
        EXPECT_DOUBLE_EQ(frame.meta.get(kEnergy), total);
        EXPECT_DOUBLE_EQ(frame.meta.get(kKinetic), 2.0 * total);
        for (int k = 0; k < 6; ++k) {
            EXPECT_DOUBLE_EQ(frame.meta.get(kStress)[k], (k + 1.0) * total);
            EXPECT_DOUBLE_EQ(frame.meta.get(kStressKinetic)[k],
                             -(k + 1.0) * total);
        }
    }

    int world = 0;
    int rank = 0;
    double local = 0.0;
    double global = 0.0;
    cpu::Frame frame;
    cpu::Context context;
    cpu::md::mpi::DomainDecomposition dd;
    cpu::md::mpi::Reduce reduce;
};

int world_size() {
    int s = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &s);
    return s;
}

} // namespace

// Cadence counts completed steps (LAMMPS `update->ntimestep`): the end of
// step index 7 completes step 8, not a multiple of 5 — no reduce.
TEST(Reduce, LaunchSkipsReductionOffCadence) {
    if (world_size() < 2)
        GTEST_SKIP()
            << "requires multiple ranks to distinguish local from global";
    ReduceSetup s;
    s.reset_partials();
    s.reduce.launch({s.context, s.frame, 0, 7});
    s.expect_totals(s.local);
}

// The end of step index 9 completes step 10: on cadence, reduced — the step
// a thermo / recorder of cadence 5 writes.
TEST(Reduce, LaunchReducesOnCompletedCadenceStep) {
    if (world_size() < 2)
        GTEST_SKIP()
            << "requires multiple ranks to distinguish local from global";
    ReduceSetup s;
    s.context.exec.initializing_forces = false;
    s.reset_partials();
    s.reduce.launch({s.context, s.frame, 0, 9});
    s.expect_totals(s.global);
}

// Force initialization (setup) reduces regardless of the cadence.
TEST(Reduce, InitializeForcesReducesOffCadence) {
    if (world_size() < 2)
        GTEST_SKIP()
            << "requires multiple ranks to distinguish local from global";
    ReduceSetup s;
    s.reset_partials();
    s.context.exec.initializing_forces = true;
    s.reduce.initialize_forces({s.context, s.frame, 0, 7});
    s.expect_totals(s.global);
}
