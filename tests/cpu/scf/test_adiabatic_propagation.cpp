#include "atomiverse/cpu/frame/frame.h"
#include "atomiverse/cpu/scf/adiabatic_propagation.h"
#include <gtest/gtest.h>
#include <numbers>

namespace
{
using namespace ATV;
using namespace ATV::cpu;
using cpu::scf::AdiabaticPropagation;
using cpu::scf::RealMatrix;
using Complex = std::complex<double>;

class AdiabaticPropagationTest : public ::testing::Test
{
  public:
    std::array<Frame, 2> frames{Frame(1), Frame(1)};
    const std::array<double, 2> times{0., std::numbers::pi / 5.};
    AdiabaticPropagationTest()
    {
        for (auto& f : frames)
            f.span(kAtom_atomic_number)[0] = 1;
    }
};

TEST_F(AdiabaticPropagationTest, RunMatchesTwoLevelExponential)
{
    // K=2I+B per fs, B²=1.25² I. exp(-itK)=exp(-2it)(cos(1.25t)I-i sin(1.25t)B/1.25).
    const AdiabaticPropagation method({1., 0.});
    const auto c = method.run(frames, times, AdiabaticPropagation::Model([](const Frame&) {
                                  constexpr double hbar = 0.6582119569509067;
                                  return std::tuple{std::vector{hbar, 3 * hbar}, RealMatrix{{0., .75}, {-.75, 0.}},
                                                    RealMatrix(xt::eye<double>(2))};
                              }));
    const auto phase = std::polar(1., -2 * times[1]) / std::numbers::sqrt2;
    EXPECT_NEAR(std::abs(c(1, 0) - phase * Complex(1., .8)), 0., 1e-12);
    EXPECT_NEAR(std::abs(c(1, 1) - phase * .6), 0., 1e-12);
    EXPECT_NEAR(std::abs(c(1, 0) * std::conj(c(1, 1)) - Complex(.30, .24)), 0., 1e-12);
}

TEST_F(AdiabaticPropagationTest, RunLeavesZeroFrequencyModeUnchanged)
{
    const AdiabaticPropagation method({.6, Complex(0., .8)});
    const auto c =
        method.run(frames, times, AdiabaticPropagation::Model([](const Frame&) {
                       return std::tuple{std::vector{0., .6582119569509067}, RealMatrix(xt::zeros<double>({2, 2})),
                                         RealMatrix(xt::eye<double>(2))};
                   }));
    EXPECT_NEAR(std::abs(c(1, 0) - .6), 0., 1e-12);
    EXPECT_NEAR(std::abs(c(1, 1) - Complex(0., .8) * std::polar(1., -times[1])), 0., 1e-12);
}

TEST_F(AdiabaticPropagationTest, RunRejectsNonSkewCoupling)
{
    const AdiabaticPropagation method({1., 0.});
    const AdiabaticPropagation::Model model = [](const Frame&) {
        return std::tuple{std::vector{0., 1.}, RealMatrix{{0., 1.}, {1., 0.}}, RealMatrix(xt::eye<double>(2))};
    };
    EXPECT_THROW((void)method.run(frames, times, model), std::invalid_argument);
}
} // namespace
