/// @file tests/cuda/dynamics/test_qeq.cu
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/qeq.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/dynamics/qeq.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cpu/potentials/force_determinism_helpers.h"
#include "cuda/precision_helpers.h"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
namespace gpu = ATV::cuda;

class QEq : public testing::Test
{
  public:
    // More than one warp, padded last cluster and periodic end neighbors.
    cpu::Frame frame{67};
    gpu::Backend backend;
    gpu::NeighborList list{2, 0.5};
    gpu::md::QEq solver{2};
    void SetUp() override
    {
        frame.box = cpu::Box::cubic(67);
        for (int i = 0; i < 67; ++i)
        {
            frame.span(kAtom_tag)[i] = i + 1;
            frame.span(kAtom_type)[i] = 1 + i % 2;
            frame.span(kAtom_mass)[i] = 1;
            frame.span(kAtom_charge)[i] = 0;
            frame.span(kAtom_x)[i] = (17 * i) % 67;
            frame.span(kAtom_y)[i] = frame.span(kAtom_z)[i] = 1;
        }
        backend.init();
        backend.materialize(frame);
        list.build({backend.context(), backend.frame()});
    }
    void TearDown() override
    {
        solver.destroy({backend.context(), backend.frame()});
        list.destroy({backend.context(), backend.frame()});
        backend.shutdown();
    }
    void solve()
    {
        gpu::BuildContext build{backend.context(), backend.frame()};
        solver.build(build);
        gpu::LaunchContext ctx{backend.context(), backend.frame(), 0, 0};
        list.launch(ctx);
        solver.launch(ctx);
        backend.sync();
        solver.on_retrieve(build);
    }
};

#ifndef ATV_GPU_HIP
TEST_F(QEq, RunMatchesCpuAcrossPeriodicTilesAndDenseFallback)
{
    cpu::md::QEq reference(2, .5);
    solver.set_total_charge(.5);
    reference.set_type(1, 3, 10);
    reference.set_type(2, 5, 14);
    solver.set_type(1, 3, 10);
    solver.set_type(2, 5, 14);
    for (bool periodic : {true, false})
    {
        if (!periodic)
            frame.box = cpu::Box{};
        auto original = frame;
        reference.run(original, "lj");
        solver.run(frame, "lj");
        EXPECT_EQ(solver.pcg_iterations()[0] > 0, periodic);
        EXPECT_NEAR(solver.net_charge(), .5, 1e-12);
        EXPECT_NEAR(solver.qeq_energy(), reference.qeq_energy(), 1e-9 * std::abs(reference.qeq_energy()));
        for (int i = 0; i < 67; ++i)
        {
            EXPECT_NEAR(solver.charges()[i], reference.charges()[i], 1e-9 * std::abs(reference.charges()[i]));
            EXPECT_DOUBLE_EQ(frame.span(kAtom_charge)[i], solver.charges()[i]);
        }
    }
}

TEST_F(QEq, RunUsesNearestCartesianImageInSkewCell)
{
    auto h = Mat3::diagonal(4., 2., 4.);
    h(0, 1) = 3.;
    cpu::Frame pair(2);
    pair.box = cpu::Box(h);
    // Fractional (0.45,0.4,0) rounds to zero, but subtracting the
    // second lattice vector puts the sites 1.2 apart, inside cutoff.
    for (int i = 0; i < 2; ++i)
    {
        pair.span(kAtom_type)[i] = i + 1;
        pair.span(kAtom_x)[i] = 3. * i;
        pair.span(kAtom_y)[i] = .8 * i;
        pair.span(kAtom_z)[i] = 0;
    }
    cpu::md::QEq reference(2);
    reference.set_type(1, 3, 10);
    reference.set_type(2, 5, 14);
    solver.set_type(1, 3, 10);
    solver.set_type(2, 5, 14);
    reference.run(pair, "lj");
    solver.run(pair, "lj");
    EXPECT_NEAR(solver.charges()[0], 2. / (24. - 2. / 1.2), 1e-12);
    EXPECT_NEAR(solver.qeq_energy(), reference.qeq_energy(), 1e-12);
}

TEST_F(QEq, RunRejectsIndefiniteUnexcitedModeBeforePublishing)
{
    cpu::Frame pair(2);
    for (int i = 0; i < 2; ++i)
    {
        pair.span(kAtom_type)[i] = 1;
        pair.span(kAtom_x)[i] = i;
        pair.span(kAtom_y)[i] = pair.span(kAtom_z)[i] = 0;
        pair.span(kAtom_charge)[i] = .25;
    }
    // Both RHS are orthogonal to the negative eigenvector (1,-1).
    solver.set_type(1, 1, .5);
    EXPECT_THROW(solver.run(pair, "lj"), std::runtime_error);
    for (int i = 0; i < 2; ++i)
        EXPECT_EQ(pair.span(kAtom_charge)[i], .25);
}
#endif

TEST_F(QEq, LaunchMatchesCpuAcrossClustersAndInclusiveCutoff)
{
    cpu::md::QEq reference(2);
    cpu::Context context;
    reference.set_type(1, 3, 10);
    reference.set_type(2, 5, 14);
    solver.set_type(1, 3, 10);
    solver.set_type(2, 5, 14);
    solver.set_total_charge(0.5);
    reference.set_total_charge(0.5);
    const auto pairs = atv_test::potentials::all_pairs_half_list(frame.nlocal());
    context.md.pair_list = &pairs;
    reference.build({context, frame});
    reference.launch({context, frame, 0, 0});
    // Exclude every pair in the force masks. QEq still needs every
    // geometric CSR entry, including tiles with no surviving mask bit.
    std::vector<int> exclusion(68);
    for (int i = 0; i < 67; ++i)
    {
        for (int j = 0; j < 67; ++j)
        {
            if (j != i)
                exclusion.push_back(j);
        }
        exclusion[i + 1] = static_cast<int>(exclusion.size()) - 68;
    }
    int* device = nullptr;
    const auto bytes = exclusion.size() * sizeof(int);
    ASSERT_EQ(gpu::device_malloc(&device, bytes), cudaSuccess);
    std::unique_ptr<int, decltype(&cudaFree)> storage(device, cudaFree);
    ASSERT_EQ(cudaMemcpy(device, exclusion.data(), bytes, cudaMemcpyHostToDevice), cudaSuccess);
    auto& md = backend.context().md;
    md.excl_offsets = device;
    md.excl_partners = device + 68;
    md.s_excl = 0;
    solve();
    ASSERT_TRUE(md.exclusions_baked);
    ASSERT_EQ(solver.n_solved(), reference.n_solved());
    EXPECT_NEAR(solver.net_charge(), 0.5, 1e-12);
    EXPECT_NEAR(solver.qeq_energy(), reference.qeq_energy(), 1e-10);
    std::vector<gpu::force_t> published(67);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(published.data(), backend.frame().atoms.charge, 67 * sizeof(gpu::force_t),
                                      cudaMemcpyDeviceToHost));
    for (int i = 0; i < 67; ++i)
    {
        EXPECT_NEAR(solver.charges()[i], reference.charges()[i], 1e-12);
        EXPECT_NEAR(published[i], reference.charges()[i], atv_test::tolerance<gpu::force_t>(1e-12, 0.2));
    }
}

TEST_F(QEq, LaunchHandlesZeroElectronegativity)
{
    solver.set_type(1, 0, 10);
    solver.set_type(2, 0, 10);
    solver.set_total_charge(1);
    solve();
    for (double q : solver.charges())
        EXPECT_NEAR(q, 1. / 67, 1e-13);
}

TEST_F(QEq, BuildRejectsShortListAndMissingParameters)
{
    solver.set_type(1, 1, 10);
    gpu::BuildContext build{backend.context(), backend.frame()};
    EXPECT_THROW(solver.build(build), std::runtime_error);
    gpu::md::QEq wide(3);
    wide.set_type(1, 1, 10);
    wide.set_type(2, 0, 10);
    EXPECT_THROW(wide.build(build), std::runtime_error);
}

TEST_F(QEq, OnRetrieveRejectsOverflowBeforePublishing)
{
    // Both PCG solutions and the multiplier are finite, but u * qtot overflows.
    solver.set_type(1, 0, 10);
    solver.set_type(2, 0, 10);
    solver.set_total_charge(1e160);
    EXPECT_THROW(solve(), std::runtime_error);
    std::vector<gpu::force_t> published(67);
    ASSERT_EQ(cudaSuccess, cudaMemcpy(published.data(), backend.frame().atoms.charge, 67 * sizeof(gpu::force_t),
                                      cudaMemcpyDeviceToHost));
    for (auto q : published)
        EXPECT_EQ(q, 0);
}

TEST_F(QEq, OnRetrieveReportsNonpositiveCurvature)
{
    solver.set_type(1, 1, 0.01);
    solver.set_type(2, -1, 0.01);
    EXPECT_THROW(solve(), std::runtime_error);
}

TEST_F(QEq, LaunchRefreshesDistancesWithoutRebuild)
{
    solver.set_type(1, 3, 10);
    solver.set_type(2, 5, 14);
    solve();
    // Move one site by less than half the skin, breaking one distance-2 edge.
    const gpu::pos_t moved = 0.125;
    frame.span(kAtom_x)[0] = moved;
    ASSERT_EQ(cudaMemcpy(backend.frame().atoms.x, &moved, sizeof(moved), cudaMemcpyHostToDevice), cudaSuccess);
    gpu::LaunchContext ctx{backend.context(), backend.frame(), 0, 1};
    list.launch(ctx);
    solver.launch(ctx);
    backend.sync();
    solver.on_retrieve({backend.context(), backend.frame()});
    EXPECT_EQ(list.rebuild_count(), 1);
    cpu::md::QEq reference(2);
    cpu::Context host;
    reference.set_type(1, 3, 10);
    reference.set_type(2, 5, 14);
    reference.build({host, frame});
    reference.launch({host, frame, 0, 1});
    for (int i = 0; i < 67; ++i)
        EXPECT_NEAR(solver.charges()[i], reference.charges()[i], 1e-12);
}

TEST_F(QEq, OnRetrieveRejectsIterationLimitWithoutPublishingAndRecovers)
{
    // Eigenvalues 2+2cos(k pi/(n+1)) are positive. H annihilates the
    // alternating RHS except at the ends. H times any 500-step Krylov
    // iterate therefore leaves at least n-1000 unit residuals in the middle.
    constexpr int n = 1024;
    cpu::Frame f(n);
    f.box = cpu::Box::orthorhombic(n + 4, 10, 10);
    for (int i = 0; i < n; ++i)
    {
        f.span(kAtom_tag)[i] = i + 1;
        f.span(kAtom_type)[i] = 1 + i % 2;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_x)[i] = i + 1;
        f.span(kAtom_y)[i] = f.span(kAtom_z)[i] = 1;
        f.span(kAtom_charge)[i] = 0.25;
    }
    gpu::Backend device;
    device.init();
    device.materialize(f);
    gpu::NeighborList neighbors{1.1, 0.25};
    gpu::md::QEq qeq(1.1);
    qeq.set_type(1, 1, 2);
    qeq.set_type(2, -1, 2);
    gpu::BuildContext build{device.context(), device.frame()};
    gpu::LaunchContext ctx{device.context(), device.frame(), 0, 0};
    neighbors.build(build);
    qeq.build(build);
    neighbors.launch(ctx);
    qeq.launch(ctx);
    device.sync();
    try
    {
        qeq.on_retrieve(build);
        ADD_FAILURE() << "expected iteration limit";
    }
    catch (const std::runtime_error& error)
    {
        EXPECT_NE(std::string(error.what()).find("iteration limit"), std::string::npos);
    }
    std::vector<gpu::force_t> published(n);
    EXPECT_EQ(
        cudaMemcpy(published.data(), device.frame().atoms.charge, n * sizeof(gpu::force_t), cudaMemcpyDeviceToHost),
        cudaSuccess);
    for (auto q : published)
        EXPECT_EQ(q, 0.25);
    // Lift every second atom beyond the cutoff. The matrix is then diagonal.
    std::vector<gpu::pos_t> y(n);
    for (int i = 0; i < n; ++i)
        y[i] = i % 2 ? 4 : 1;
    ASSERT_EQ(cudaMemcpy(device.frame().atoms.y, y.data(), n * sizeof(gpu::pos_t), cudaMemcpyHostToDevice),
              cudaSuccess);
    neighbors.launch(ctx);
    qeq.launch(ctx);
    device.sync();
    qeq.on_retrieve(build);
    for (int i = 0; i < n; ++i)
        EXPECT_DOUBLE_EQ(qeq.charges()[i], i % 2 ? 0.5 : -0.5);
    qeq.destroy({device.context(), device.frame()});
    neighbors.destroy({device.context(), device.frame()});
    device.shutdown();
}
} // namespace
