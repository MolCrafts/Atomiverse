#pragma once
#include "cpu/observe/esp_charges_helpers.h"

namespace
{
using namespace ATV;
using namespace atv_test::esp;
template <class Device, class Host>
void compare_potential(const Device& device, const Host& host)
{
    auto f = h2o_frame();
    const auto grid = host.grid(f);
    ASSERT_EQ(device.grid(f), grid);
    auto compare = [&](const std::vector<double>& charges, double total) {
        const auto values = point_charge_potential(f, charges, grid);
        const auto expected = host.fit_potential(values, grid, f, total);
        const auto q = device.fit_potential(values, grid, f, total);
        ASSERT_EQ(q.size(), expected.size());
        for (size_t i = 0; i < q.size(); ++i)
            EXPECT_NEAR(q[i], expected[i], 1e-9 * std::abs(expected[i]));
    };
    compare(kTrueQ, 0);

    // Identical H columns leave only their sum observable. Compare the
    // minimum-norm split with a nonzero charge constraint on the same grid.
    f.span(kAtom_y)[2] = f.span(kAtom_y)[1];
    compare({-0.2, 0.4, 0.8}, 1);
}
} // namespace
