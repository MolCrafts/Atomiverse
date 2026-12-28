#include "atomiverse/cpu/potentials/gb_obc1.h"
#include "atomiverse/cuda/driver/backend.cuh"
#include "atomiverse/cuda/potentials/gb_obc1.cuh"
#include "cuda/open_space_helpers.h"
#include "gb_obc_helpers.h"

TEST(GbObc1, LaunchMatchesCpu) {
    atv_test::check_obc<ATV::cpu::GbObc1, ATV::cuda::GbObc1>();
}

TEST(GbObc1, LaunchScattersPartialClusterToOwnedRows) {
    using namespace ATV;
    cpu::Frame frame(33);
    frame.box = cpu::Box::cubic(50);
    for (int i = 0; i < 33; ++i) {
        frame.span(kAtom_x)[i] = 1 + (i * 17) % 33;
        frame.span(kAtom_tag)[i] = 100 + i;
        frame.span(kAtom_charge)[i] = 0;
        frame.span(kAtom_type)[i] = 0;
    }
    ATV::cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    ATV::cuda::NeighborList list{5, 0.5};
    auto& runtime = backend.context();
    runtime.units = units::from_style("real");
    auto& device = backend.frame();
    list.build({runtime, device});
    list.launch({runtime, device, 0, 0});
    backend.sync();
    std::vector<int> ids(33);
    ASSERT_EQ(cudaMemcpy(ids.data(), list.pairs().cl_orig_index,
                         33 * sizeof(int), cudaMemcpyDeviceToHost),
              cudaSuccess);
    EXPECT_FALSE(std::is_sorted(ids.begin(), ids.end()));
    using Model = ATV::cuda::GbObc1;
    Model gb({1.5}, {0.8}, Model::Mode::CutoffNonPeriodic, 5);
    gb.build({runtime, device});
    gb.launch({runtime, device, 0, 0});
    backend.sync();
    gb.on_retrieve({runtime, device});
    for (int i = 0; i < 33; ++i) {
        EXPECT_EQ(gb.radius_tags()[i], 100 + i);
        double sum = 0;
        for (int j = 0; j < 33; ++j) {
            double r =
                std::abs(frame.span(kAtom_x)[i] - frame.span(kAtom_x)[j]);
            if (i != j && r < 5)
                sum += potentials::internal::obc_screen<false, true>(1.41,
                                                                     1.128, r);
        }
        EXPECT_NEAR(
            gb.born_radii()[i],
            potentials::internal::obc_radius<true>(1.5, 1.41, sum).radius,
            1e-12);
    }
    gb.destroy({runtime, device});
    list.destroy({runtime, device});
}

TEST(GbObc1, OnRetrieveReportsEarlierInvalidType) {
    using namespace ATV;
    cpu::Frame frame(1);
    frame.box = cpu::Box::cubic(16);
    frame.span(kAtom_type)[0] = 1;
    frame.span(kAtom_charge)[0] = 0;
    ATV::cuda::Backend backend;
    backend.init();
    backend.materialize(frame);
    auto& runtime = backend.context();
    runtime.units = units::from_style("real");
    auto& device = backend.frame();
    ATV::cuda::GbObc1 gb({1.5}, {0.8});
    gb.build({runtime, device});
    gb.launch({runtime, device, 0, 0});
    backend.sync();
    ASSERT_EQ(cudaMemset(device.atoms.type, 0, sizeof(*device.atoms.type)),
              cudaSuccess);
    gb.launch({runtime, device, 0, 1});
    backend.sync();
    EXPECT_THROW(gb.on_retrieve({runtime, device}), std::invalid_argument);
    gb.destroy({runtime, device});
}

TEST(GbObc1, LaunchKeepsAMoleculeAcrossTheCellFaceWhole) {
    atv_test::check_obc_across_face<ATV::cuda::GbObc1>();
}
