#include "atomiverse/cpu/minimize/joint_cell_relax.h"
#include "atomiverse/cpu/minimize/minimize.h"
#include "atomiverse/cpu/potentials/bond_harmonic.h"
#include "atomiverse/cuda/device/error.cuh"
#include "atomiverse/cuda/minimize/minimize.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include <gtest/gtest.h>

namespace {
using namespace ATV;

class StopProbe final : public cuda::Component {
  public:
    explicit StopProbe(bool nan) : nan_(nan) {}
    std::string name() const override { return "stop_probe"; }
    void launch(const cuda::LaunchContext& ctx) override {
        if (nan_) {
            auto& energy = ctx.frame.scalars->energy;
            ATV_CUDA_CHECK(
                cudaMemsetAsync(&energy, 0xff, sizeof(energy),
                                static_cast<cudaStream_t>(ctx.runtime.stream)));
        } else {
            ctx.runtime.loop.status->stop_requested = true;
            ctx.runtime.loop.status->reason = name();
        }
    }

  private:
    bool nan_;
};

TEST(JointIsotropicRelax, LaunchMatchesCpuCombinedStep) {
    cpu::Frame host(2), device(2);
    for (auto* f : {&host, &device}) {
        f->box = cpu::Box::cubic(16);
        for (int i = 0; i < 2; ++i) {
            f->span(kAtom_tag)[i] = i + 1;
            f->span(kAtom_type)[i] = 0;
            f->span(kAtom_mass)[i] = 12;
            f->span(kAtom_x)[i] = 1 + 2 * i;
            f->span(kAtom_y)[i] = f->span(kAtom_z)[i] = 1;
        }
        f->clear_tag_index();
        f->rebuild_tag_index(0, 2);
        f->add_bond(1, 2, 0);
        f->build_special_list();
    }
    cpu::minimizer::Minimize cpu_run;
    cuda::minimizer::Minimize gpu_run;
    cpu::minimizer::JointIsotropicRelax ref(0, 0.125);
    cuda::minimizer::JointIsotropicRelax cell(0, 0.125);
    ref.alpha0 = cell.alpha0 = 384;
    ref.max_scale = cell.max_scale = 0.125;
    cpu_run.set_units("lj");
    gpu_run.set_units("lj");
    cpu_run.set_optimizer_ref(ref);
    gpu_run.set_optimizer_ref(cell);
    // The cap gives r = (2 + 2 * 0.125) * 1.125 exactly. An omitted
    // scale on the atomic step leaves a nonzero force in every precision.
    constexpr double rest = 2.53125;
    cpu_run.set_evaluator(cpu::BondHarmonic{{2}, {rest}});
    gpu_run.set_evaluator(cuda::BondHarmonic{{2}, {rest}});
    cpu_run.build();
    gpu_run.build();
    ASSERT_EQ(cpu_run.run(host, 1), 1);
    ASSERT_EQ(gpu_run.run(device, 1), 1);
    EXPECT_EQ(device.box.length(0), 18);
    EXPECT_EQ(device.box.length(0), host.box.length(0));
    EXPECT_EQ(cell.pressure(), ref.pressure());
    EXPECT_EQ(cell.max_force(), 0);
    EXPECT_EQ(cell.max_force(), ref.max_force());
    EXPECT_EQ(device.meta.get(kEnergy), host.meta.get(kEnergy));
    for (int d = 0; d < 6; ++d)
        EXPECT_EQ(device.meta.get(kStress)[d], host.meta.get(kStress)[d]);
    for (int i = 0; i < 2; ++i) {
        EXPECT_EQ(device.span(kAtom_x)[i], host.span(kAtom_x)[i]);
        EXPECT_EQ(device.span(kAtom_fx)[i], host.span(kAtom_fx)[i]);
    }

    // At rest the pressure criterion passes. Either stop must override it.
    for (bool nan : {false, true}) {
        cuda::minimizer::Minimize stopped;
        stopped.set_units("lj");
        stopped.set_optimizer(cuda::minimizer::JointIsotropicRelax{});
        stopped.set_evaluator(cuda::BondHarmonic{{2}, {rest}});
        stopped.add_criterion(cuda::PressureConverged{});
        stopped.add_criterion(cuda::StopOnNaN{});
        stopped.on(minimizer::Phase::convergence_check).add(StopProbe{nan}, -1);
        stopped.build();
        EXPECT_EQ(stopped.run(device, BigInt{1} << 40), 1);
        EXPECT_FALSE(stopped.converged());
        EXPECT_EQ(stopped.stop_reason(), nan ? "stop_on_nan" : "stop_probe");
    }
}
} // namespace
