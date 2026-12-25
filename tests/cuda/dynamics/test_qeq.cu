/// @file tests/cuda/dynamics/test_qeq.cu
#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/dynamics/qeq.h"
#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cuda/device/allocation.cuh"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/dynamics/qeq.cuh"
#include "atomiverse/cuda/neighbor/neighbor_list.cuh"
#include "cuda/precision_helpers.h"
#include <gtest/gtest.h>

namespace {
using namespace ATV;
namespace gpu = ATV::cuda;

class QEq : public testing::Test {
  protected:
    // More than one warp, padded last cluster and periodic end neighbors.
    cpu::Frame frame{67};
    gpu::Backend backend;
    gpu::NeighborList list{2, 0.5};
    gpu::md::QEq solver{2};
    void SetUp() override {
        frame.box = cpu::Box::cubic(67);
        for (int i = 0; i < 67; ++i) {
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
    void TearDown() override {
        solver.destroy({backend.context(), backend.frame()});
        list.destroy({backend.context(), backend.frame()});
        backend.shutdown();
    }
    void solve() {
        gpu::BuildContext build{backend.context(), backend.frame()};
        solver.build(build);
        gpu::LaunchContext ctx{backend.context(), backend.frame(), 0, 0};
        list.launch(ctx);
        solver.launch(ctx);
        backend.sync();
        solver.on_retrieve(build);
    }
};

TEST_F(QEq, LaunchMatchesCpuAcrossClustersAndInclusiveCutoff) {
    cpu::md::QEq reference(2);
    cpu::Context context;
    reference.set_type(1, 3, 10).set_type(2, 5, 14);
    solver.set_type(1, 3, 10).set_type(2, 5, 14);
    solver.qtot = reference.qtot = 0.5;
    reference.build({context, frame});
    reference.launch({context, frame, 0, 0});
    // Exclude every pair in the force masks. QEq still needs every
    // geometric CSR entry, including tiles with no surviving mask bit.
    std::vector<int> exclusion(68);
    for (int i = 0; i < 67; ++i) {
        for (int j = 0; j < 67; ++j)
            if (j != i)
                exclusion.push_back(j);
        exclusion[i + 1] = static_cast<int>(exclusion.size()) - 68;
    }
    int* device = nullptr;
    const auto bytes = exclusion.size() * sizeof(int);
    ASSERT_EQ(gpu::device_malloc(&device, bytes), cudaSuccess);
    std::unique_ptr<int, decltype(&cudaFree)> storage(device, cudaFree);
    ASSERT_EQ(
        cudaMemcpy(device, exclusion.data(), bytes, cudaMemcpyHostToDevice),
        cudaSuccess);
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
    ASSERT_EQ(cudaSuccess,
              cudaMemcpy(published.data(), backend.frame().atoms.charge,
                         67 * sizeof(gpu::force_t), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 67; ++i) {
        EXPECT_NEAR(solver.charges()[i], reference.charges()[i], 1e-12);
        EXPECT_NEAR(published[i], reference.charges()[i],
                    atv_test::tolerance<gpu::force_t>(1e-12, 0.2));
    }
}

TEST_F(QEq, LaunchHandlesZeroElectronegativity) {
    solver.set_type(1, 0, 10).set_type(2, 0, 10);
    solver.qtot = 1;
    solve();
    for (double q : solver.charges())
        EXPECT_NEAR(q, 1. / 67, 1e-13);
}

TEST_F(QEq, BuildRejectsShortListAndMissingParameters) {
    solver.set_type(1, 1, 10);
    gpu::BuildContext build{backend.context(), backend.frame()};
    EXPECT_THROW(solver.build(build), std::runtime_error);
    solver.set_type(2, 0, 10);
    solver.cutoff = 3;
    EXPECT_THROW(solver.build(build), std::runtime_error);
}

TEST_F(QEq, OnRetrieveReportsNonpositiveCurvature) {
    solver.set_type(1, 1, 0.01).set_type(2, -1, 0.01);
    EXPECT_THROW(solve(), std::runtime_error);
}
} // namespace
