#include "atomiverse/core/frame_schema.h"
#include "atomiverse/cpu/vibration/ir_intensities.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace ATV;
using cpu::vib::ir_intensities;

TEST(IrIntensities, IrIntensitiesProjectsSignedOffAxisDipoles)
{
    cpu::Frame frame(3);
    std::array<double, 27> d{};
    std::array<double, 18> modes{};
    for (int i = 0; i < 3; ++i)
    {
        frame.span(kAtom_atomic_number)[i] = 1;
        const double coefficient = i == 1 ? -2.0 : 1.0;
        d[9 * i + 2] = 0.5 * coefficient; // x motion changes the z dipole
        modes[6 * static_cast<std::size_t>(i)] = (1 - i) / std::numbers::sqrt2;
        modes[6 * i + 1] = coefficient / std::sqrt(6.0);
    }
    const auto intensities = ir_intensities(frame, modes, {9, 2}, d, {9, 3});
    ASSERT_EQ(intensities.size(), 2U);
    EXPECT_NEAR(intensities[0], 0, 1e-10);
    // CODATA 2014, Rev. Mod. Phys. 88, 035009. Bright stretch: K * 6 * (0.5 e)^2 / 1.008 u.
    constexpr double bright = 1450.7144736739328;
    EXPECT_NEAR(intensities[1], bright, 1e-8 * bright);
}

TEST(IrIntensities, IrIntensitiesChecksExtentsBeforeContraction)
{
    cpu::Frame frame(1);
    frame.span(kAtom_atomic_number)[0] = 1;
    const std::array<double, 9> d{};
    EXPECT_TRUE(ir_intensities(frame, {}, {3, 0}, d, {3, 3}).empty());
    EXPECT_THROW((void)ir_intensities(frame, d, {3, 2}, d, {3, 3}), std::invalid_argument);
    EXPECT_THROW((void)ir_intensities(frame, d, {3, 3}, {}, {3, 3}), std::invalid_argument);
    EXPECT_THROW((void)ir_intensities(frame, {}, {3, std::numeric_limits<std::size_t>::max()}, d, {3, 3}),
                 std::invalid_argument);
    EXPECT_THROW((void)ir_intensities(cpu::Frame{}, {}, {0, 0}, {}, {0, 3}), std::invalid_argument);
    frame.span(kAtom_atomic_number)[0] = 99;
    EXPECT_THROW((void)ir_intensities(frame, {}, {3, 0}, d, {3, 3}), std::invalid_argument);
}
} // namespace
