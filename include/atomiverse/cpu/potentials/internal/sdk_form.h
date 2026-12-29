/// @brief Normalized SDK wells shared by pair and angle coefficients.
#pragma once

#include <stdexcept>
#include <string_view>

namespace ATV::cpu::internal
{
enum class SDKPower
{
    lj96,
    lj124,
    lj125,
    lj126,
    off,
    mixed
};

struct SDKForm
{
    SDKPower power;
    int n, m;
    double scale;

    // C = n/(n-m) (n/m)^(m/(n-m)) fixes the well depth at epsilon.
    static constexpr SDKForm lookup(std::string_view label)
    {
        if (label == "lj9_6")
            return {SDKPower::lj96, 9, 6, 6.75};
        if (label == "lj12_4")
            return {SDKPower::lj124, 12, 4, 2.59807621135332};
        if (label == "lj12_5")
            return {SDKPower::lj125, 12, 5, 3.20377984125109};
        if (label == "lj12_6")
            return {SDKPower::lj126, 12, 6, 4};
        throw std::invalid_argument("SDK: expected lj9_6, lj12_4, lj12_5 or lj12_6");
    }
};
} // namespace ATV::cpu::internal
