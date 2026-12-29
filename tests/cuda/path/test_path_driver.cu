#include "atomiverse/cpu/replica/replica_set.h"
#include "atomiverse/cuda/path/path_driver.cuh"
#include "atomiverse/cuda/potentials/bond_harmonic.cuh"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
namespace gpu = ATV::cuda;
__global__ void mark_images(gpu::ReplicaBand band)
{
    int i = threadIdx.x;
    band.steps[i] = i;
    band.converged[i] = 1;
}
class MarkImages final : public gpu::Optimizer, public gpu::BandOperation
{
  public:
    [[nodiscard]] std::string name() const override { return "mark_images"; }
    [[nodiscard]] bool graph_capturable() const override { return true; }
    void launch(const gpu::LaunchContext& ctx) override
    {
        auto band = *ctx.runtime.replicas;
        mark_images<<<1, band.size, 0, static_cast<cudaStream_t>(ctx.runtime.stream)>>>(band);
    }
};

TEST(PathDriver, RunSelectsFirstMaximumAfterOneEvaluation)
{
    cpu::Frame initial(2);
    initial.box = cpu::Box::cubic(32);
    for (int i = 0; i < 2; ++i)
    {
        initial.span(kAtom_tag)[i] = i ? 7 : 41;
        initial.span(kAtom_mass)[i] = 1;
        initial.span(kAtom_x)[i] = i;
        initial.span(kAtom_y)[i] = initial.span(kAtom_z)[i] = 0;
        initial.span(kAtom_fx)[i] = 7;
    }
    initial.rebuild_tag_index(0, 2);
    initial.add_bond(41, 7, 0);
    auto end = initial;
    end.span(kAtom_x)[1] = 3;
    cpu::LinearInterpolation expansion(end, 3);
    cpu::ReplicaSet reference(initial, expansion);
    for (int i = 0; i < 3; ++i)
    {
        auto& f = reference.frame(i);
        double dr = f.span(kAtom_x)[1] - 2;
        f.meta.get(kEnergy) = dr * dr;
        f.meta.get(kStep) = i;
    }
    auto expected = initial;
    reference.collapse_into(expected, expansion);
    gpu::PathDriver driver;
    driver.set_evaluator(gpu::BondHarmonic{{1}, {2}});
    driver.on(path::Phase::search_direction).add(MarkImages{}, 0);
    driver.build();
    EXPECT_EQ(driver.run(initial, expansion, 1), 1);
    EXPECT_TRUE(driver.converged());
    EXPECT_EQ(initial.meta.get(kStep), expected.meta.get(kStep));
    EXPECT_EQ(initial.meta.get(kEnergy), expected.meta.get(kEnergy));
    EXPECT_EQ(initial.span(kAtom_x)[1], expected.span(kAtom_x)[1]);
    EXPECT_EQ(initial.span(kAtom_tag)[0], 41);
    EXPECT_EQ(initial.span(kAtom_tag)[1], 7);
    EXPECT_EQ(initial.span(kAtom_bond_atom)(0, 0), 7);
    EXPECT_EQ(initial.span(kAtom_fx)[1], 7);
}

TEST(PathDriver, RunLeavesFrameUntouchedAtZeroBudget)
{
    cpu::Frame initial(2);
    initial.meta.get(kStep) = 17;
    initial.span(kAtom_x)[0] = 1.25;
    gpu::PathDriver driver;
    driver.set_evaluator(gpu::BondHarmonic{{1}, {2}});
    driver.on(path::Phase::search_direction).add(MarkImages{}, 0);
    driver.build();
    EXPECT_EQ(driver.run(initial, cpu::IdentityReplication{{1, 2}}, 0), 0);
    EXPECT_FALSE(driver.converged());
    EXPECT_EQ(initial.meta.get(kStep), 17);
    EXPECT_EQ(initial.span(kAtom_x)[0], 1.25);
}

TEST(PathDriver, BuildRejectsHostCriteria)
{
    gpu::PathDriver driver;
    driver.set_evaluator(gpu::BondHarmonic{{1}, {2}});
    driver.on(path::Phase::search_direction).add(MarkImages{}, 0);
    driver.add_criterion(gpu::StopOnNaN{});
    EXPECT_THROW(driver.build(), std::invalid_argument);
}
} // namespace
