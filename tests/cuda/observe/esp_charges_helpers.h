#pragma once
#include "cpu/observe/esp_charges_helpers.h"

namespace {
template <class Device, class Host>
void compare_potential(const Device& device, const Host& host) {
    const auto f = h2o_frame();
    const auto grid = host.grid(f);
    ASSERT_EQ(device.grid(f), grid);
    const auto values = point_charge_potential(f, kTrueQ, grid);
    const auto expected = host.fit_potential(values, grid, f, 0);
    const auto q = device.fit_potential(values, grid, f, 0);
    ASSERT_EQ(q.size(), expected.size());
    for (size_t i = 0; i < q.size(); ++i)
        EXPECT_NEAR(q[i], expected[i], 1e-9 * std::abs(expected[i]));
}
} // namespace
