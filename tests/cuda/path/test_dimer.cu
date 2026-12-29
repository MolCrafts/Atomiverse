#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cuda/driver/criterion.cuh"
#include "atomiverse/cuda/path/dimer.cuh"
#include <gtest/gtest.h>

namespace
{
using namespace ATV;
constexpr bool fp64 = cuda::kPrecisionMode == cuda::PrecisionMode::Double;

TEST(Dimer, ConstructorRejectsInvalidSearchParameters)
{
    EXPECT_THROW(cuda::path::Dimer(.01, .03, 0), std::invalid_argument);
    EXPECT_THROW(cuda::path::Dimer(.01, .03, 1, NAN), std::invalid_argument);
}

TEST(Dimer, RunRejectsNonfinitePosition)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_mass)[0] = 1;
    cuda::path::Dimer d;
    d.use_inverted_harmonic();
    f.span(kAtom_x)[0] = NAN;
    EXPECT_THROW(d.run(f, 1), std::domain_error);
}

TEST(Dimer, RunRestoresPhysicalPlanarSaddle)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_x)[0] = .15;
    f.span(kAtom_y)[0] = .20;
    cuda::path::Dimer d(.01, .03);
    d.use_inverted_harmonic(2, 2);
    ASSERT_EQ(d.run(f, 1), 1);
    EXPECT_FALSE(d.converged());
    double tol = fp64 ? 1e-12 : 1e-6;
    EXPECT_NEAR(f.span(kAtom_x)[0], .132, tol);
    EXPECT_NEAR(f.span(kAtom_y)[0], .176, tol);
    EXPECT_NEAR(f.span(kAtom_fx)[0], -.264, tol);
    EXPECT_NEAR(f.span(kAtom_fy)[0], .352, tol);
    EXPECT_NEAR(f.meta.get(kEnergy), -.013552, tol);
    EXPECT_NEAR(d.max_force(), .44, tol);
    d.set_convergence(.45);
    EXPECT_EQ(d.run(f, BigInt{1} << 40), 1);
    EXPECT_TRUE(d.converged());
    EXPECT_EQ(d.stop_reason(), "dimer_saddle");
    EXPECT_NEAR(f.meta.get(kEnergy), -.013552, tol);
}

TEST(Dimer, RunRequiresAgreementWithForceCriterion)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_x)[0] = .04;
    cuda::path::Dimer d;
    d.use_inverted_harmonic();
    d.add_criterion(cuda::ForceConverged{.01});
    EXPECT_EQ(d.run(f, 1), 1);
    EXPECT_FALSE(d.converged());
    EXPECT_NEAR(f.span(kAtom_x)[0], .02, fp64 ? 1e-12 : 1e-6);
}

__global__ void vote_at(BigInt iteration, const int* enabled, Verdict* vote)
{
    if (*enabled)
        *vote = iteration == 8 ? Verdict::Stop : Verdict::Continue;
}

class StopAtNine final : public cuda::Criterion
{
  public:
    [[nodiscard]] std::string name() const override { return "stop_at_nine"; }
    Verdict verdict(const cuda::LoopState& state) override
    {
        return state.iteration == 8 ? Verdict::Stop : Verdict::Continue;
    }
    [[nodiscard]] DevicePolicy device_policy() const override
    {
        return [](const ConvergenceMetrics*, BigInt iteration, const int* enabled, Verdict* vote, void* stream) {
            vote_at<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(iteration, enabled, vote);
        };
    }
};

TEST(Dimer, RunHonorsGuardAcrossChunks)
{
    cpu::Frame f(1);
    f.box = cpu::Box::cubic(20);
    f.span(kAtom_mass)[0] = 1;
    f.span(kAtom_tag)[0] = 1;
    f.span(kAtom_x)[0] = .45;
    cuda::path::Dimer d;
    d.use_inverted_harmonic();
    d.add_criterion(StopAtNine{});
    EXPECT_EQ(d.run(f, 23), 9);
    EXPECT_FALSE(d.converged());
    EXPECT_EQ(d.stop_reason(), "stop_at_nine");
    EXPECT_NEAR(f.span(kAtom_x)[0], .05, fp64 ? 1e-12 : 1e-6);
}
} // namespace
