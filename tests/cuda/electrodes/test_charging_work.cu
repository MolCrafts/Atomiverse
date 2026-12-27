#include "atomiverse/cuda/electrodes/charging_work.cuh"
#include "cuda/dynamics/noise_helpers.h"

namespace {
using namespace ATV;
using ATV::cuda::electrodes::ChargingWork;
TEST(ChargingWork, LaunchSumsOnlyAppliedPotentials) {
    cpu::Frame f(1025);
    f.box = cpu::Box::cubic(32);
    for (int i = 0; i < 1025; ++i) {
        f.span(kAtom_type)[i] = i % 3 + 1;
        f.span(kAtom_tag)[i] = i;
        f.span(kAtom_mass)[i] = 1;
        f.span(kAtom_charge)[i] = i % 3 + 1;
    }
    atv_test::dynamics::StreamDeviceInput input(f);
    ChargingWork work({4, 2, 1}, {9, -1, .5});
    work.build({input.context, input.frame});
    work.launch({input.context, input.frame, 0, 0});
    // Remove the first type-1 contribution on a step without energy demand.
    auto* charge = input.frame.atoms.charge;
    ATV_CUDA_CHECK(cudaMemsetAsync(charge, 0, sizeof(*charge), input.stream));
    input.context.exec.energy_requested = false;
    work.launch({input.context, input.frame, 0, 1});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    work.on_retrieve({input.context, input.frame});
    ATV::cuda::to_cpu(input.frame, f);
    const auto first = input.context.units.electric_potential(342 * 1.5);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergy), first);
    EXPECT_DOUBLE_EQ(f.meta.get(kEnergyChargingWork), first);
    EXPECT_DOUBLE_EQ(work.last_work(),
                     input.context.units.electric_potential(342 * 1.5 + .5));
}
TEST(ChargingWork, LaunchClearsWorkWithoutAppliedGroups) {
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(32);
    f.span(kAtom_type)[0] = 1;
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_charge)[0] = 2;
    atv_test::dynamics::StreamDeviceInput input(f);
    ChargingWork work({}, {});
    work.build({input.context, input.frame});
    work.launch({input.context, input.frame, 0, 0});
    ATV_CUDA_CHECK(cudaStreamSynchronize(input.stream));
    work.on_retrieve({input.context, input.frame});
    EXPECT_EQ(work.last_work(), 0);
}
} // namespace
