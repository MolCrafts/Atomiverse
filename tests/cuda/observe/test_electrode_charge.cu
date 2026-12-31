#include "atomiverse/cpu/frame/transfer.h"
#include "atomiverse/cpu/observe/electrode_charge.h"
#include "atomiverse/cuda/frame/transfer.cuh"
#include "atomiverse/cuda/observe/electrode_charge.cuh"
#include <gtest/gtest.h>

namespace ATV
{

TEST(ElectrodeChargeObserver, BuildRejectsMissingOwnedAtomTypes)
{
    ATV::cuda::Frame frame;
    frame.n_local_ = frame.n_atoms_ = 1;
    ATV::cuda::Context ctx;
    ATV::cuda::ElectrodeChargeObserver obs({1});
    try
    {
        obs.build({ctx, frame});
        FAIL() << "Accepted owned atoms without types";
    }
    catch (const std::invalid_argument& error)
    {
        EXPECT_NE(std::string(error.what()).find(atom_field_how_to("type")), std::string::npos);
    }
}

TEST(ElectrodeChargeObserver, LaunchMatchesOwnedCpuTotalsAfterChargeChange)
{
    cpu::Frame host(514);
    host.box = cpu::Box::cubic(20);
    for (int i = 0; i < 514; ++i)
    {
        host.span(kAtom_type)[i] = 1 + i % 4;
        host.span(kAtom_charge)[i] = 0.25;
        host.span(kAtom_mass)[i] = 1;
        host.span(kAtom_tag)[i] = i + 1;
    }
    auto frame = cpu::to_cuda(host);
    frame.n_local_ = 513;
    frame.n_ghost_ = 1;
    host.set_nlocal(513);
    frame.n_atoms_ = 513;
    const std::vector<int> types{4, 7, 1, 2};
    cpu::ElectrodeChargeObserver cpu_obs(types, 1);
    ATV::cuda::ElectrodeChargeObserver obs(types, 1);
    cpu::Context cpu_ctx;
    ATV::cuda::Context ctx;
    ctx.md.dynamic_charges = true;
    thrust::device_vector<long long> clock(1);
    ctx.device_step = clock.data().get();
    obs.build({ctx, frame});
    for (int step = 0; step < 2; ++step)
    {
        cpu_obs.prepare(1, step != 0);
        obs.prepare(1, step != 0);
        clock[0] = step;
        obs.setup_output({ctx, frame, 0, step});
        host.span(kAtom_charge)[0] = -0.5 * step;
        ATV::cuda::update_inputs(host, frame, InputChange::Charge);
        cpu_obs.launch({cpu_ctx, host, 0, step});
        obs.launch({ctx, frame, 0, step});
        obs.on_retrieve({ctx, frame});
        EXPECT_EQ(obs.total_charges(), cpu_obs.total_charges());
        EXPECT_EQ(obs.sample_steps(), cpu_obs.sample_steps());
        EXPECT_EQ(obs.sample_charges(), cpu_obs.sample_charges());
    }
    obs.destroy({ctx, frame});
    ATV::cuda::destroy(frame);
}

} // namespace ATV
