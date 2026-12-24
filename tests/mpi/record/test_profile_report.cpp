/// @file tests/mpi/record/test_profile_report.cpp
/// @brief Multi-rank tests of `cpu::reduce_profile`
///        (cpu/record/profile_report.h): it reduces over the driver's domain
///        communicator and refuses ranks whose site tables differ.
///
/// Runs at N=1 and N=2.

#include <gtest/gtest.h>

#include <mpi.h>

#include <stdexcept>
#include <string>

#include "atomiverse/cpu/communication/domain.h"
#include "atomiverse/cpu/component/context.h"
#include "atomiverse/cpu/record/profile_report.h"

using namespace ATV;

namespace {

/// A spatial Context that borrows MPI_COMM_WORLD as its cart_comm.
struct WorldContext {
    cpu::Context context;
    cpu::md::mpi::DomainDecomposition dd;

    WorldContext() {
        MPI_Comm_rank(MPI_COMM_WORLD, &context.mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &context.mpi_size);
        dd.cart_comm = MPI_COMM_WORLD;
        context.md.dd = &dd;
    }
    ~WorldContext() { dd.cart_comm = MPI_COMM_NULL; }
};

Profile one_site(const std::string& component, double seconds) {
    Profile p("cpu", "steady_clock");
    p.record(p.register_site(ProfileKey{"md", "force", ProfileCategory::pair,
                                        component, ""}),
             seconds);
    p.set_loop(seconds, 1, 10, 2);
    return p;
}

} // namespace

TEST(ProfileReport, ReduceUsesDomainCommunicator) {
    WorldContext world;
    const int rank = world.context.mpi_rank;
    const int size = world.context.mpi_size;
    const Profile reduced =
        cpu::reduce_profile(one_site("lj_cut", 1.0 + rank), world.context);
    const Profile::Ranks* r = reduced.ranks();
    ASSERT_NE(r, nullptr);
    EXPECT_EQ(r->ranks, size);
    EXPECT_DOUBLE_EQ(r->sites[0].min, 1.0);
    EXPECT_DOUBLE_EQ(r->sites[0].max, static_cast<double>(size));
    EXPECT_DOUBLE_EQ(r->sites[0].avg, (1.0 + size) / 2.0);
}

TEST(ProfileReport, ReduceSkipsCommunicatorWithoutDomain) {
    cpu::Context ctx;
    MPI_Comm_rank(MPI_COMM_WORLD, &ctx.mpi_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ctx.mpi_size);
    // A full replica (no decomposition) reduces over itself only, so ranks
    // running different replicas never meet in a collective.
    const Profile reduced = cpu::reduce_profile(
        one_site("replica_" + std::to_string(ctx.mpi_rank), 1.0), ctx);
    EXPECT_EQ(reduced.ranks()->ranks, 1);
}

TEST(ProfileReport, ReduceThrowsOnSiteMismatch) {
    WorldContext world;
    if (world.context.mpi_size < 2)
        GTEST_SKIP() << "a site mismatch needs two ranks";
    const Profile local =
        one_site(world.context.mpi_rank == 0 ? "lj_cut" : "coul_long", 1.0);
    EXPECT_THROW(cpu::reduce_profile(local, world.context), std::runtime_error);
}
