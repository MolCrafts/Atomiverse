/// @file src/cpu/semiempirical/xtb_cutoff.h
/// @brief Physical coverage of a molecular neighbor list before coordinate rounding.
#pragma once

#include "atomiverse/core/precision.h"
#include "atomiverse/cpu/frame/box.h"
#include <array>
#include <cmath>
#include <limits>

namespace ATV::cpu::semiempirical::internal
{
struct Gfn2Position
{
    std::array<StorageReal, 3> point{};
    std::array<ImageInt, 3> image{};

    bool operator==(const Gfn2Position&) const = default;
};

// Compare |scale (a - b + H (ia - ib))|^2 with (radius + tail)^2. The radius
// is scaled into [0.5, 1). The error bound selects an exact comparison,
// never extra reach. With different images the shift can nearly cancel
// the coordinate difference, so retain all terms in that case too.
inline bool within_cutoff(const Gfn2Position& a, const Gfn2Position& b, const Box& box, double scale, int exponent,
                          double radius, double tail)
{
    if (a.image == b.image)
    {
        double gap = -radius * radius;
        for (int d = 0; d < 3; ++d)
        {
            const double delta = std::scalbn(static_cast<double>(a.point[d]) - b.point[d], -exponent);
            const double scaled = delta * scale;
            gap += scaled * scaled;
        }
        if (!std::isfinite(gap) || std::abs(gap) > 8 * std::numeric_limits<double>::epsilon())
            return gap <= 0.;
    }

    // FMA splits each product into two parts. FastTwoSum keeps their
    // nonzero parts in increasing magnitude, so the last gives the sign.
    // Each component has two endpoints and up to three split cell products.
    // Splitting the unit conversion doubles these eight terms. Squaring
    // needs at most 16 * 17 / 2 products per axis and three for the cutoff.
    std::array<double, std::size_t{2} * (3 * 136 + 3)> parts{};
    std::size_t size = 0;
    auto add = [&](double term) {
        std::size_t kept = 0;
        for (std::size_t k = 0; k < size; ++k)
        {
            double other = parts[k];
            if (std::abs(term) < std::abs(other))
                std::swap(term, other);
            const double sum = term + other;
            const double low = other - (sum - term);
            if (low != 0.)
                parts[kept++] = low;
            term = sum;
        }
        if (term != 0.)
            parts[kept++] = term;
        size = kept;
    };
    auto add_product = [&](double x, double y) {
        const double product = std::fma(x, y, 0.);
        add(std::fma(x, y, -product));
        add(product);
    };
    for (int d = 0; d < 3; ++d)
    {
        std::array<double, 16> terms{a.point[d], -b.point[d]};
        int n = 2;
        for (int k = 0; k < 3; ++k)
        {
            // Widen before subtraction to cover the full image range.
            const double count = static_cast<double>(a.image[k]) - b.image[k];
            const double cell = box.cell()(d, k);
            if (count == 0. || cell == 0.)
                continue;
            const double shift = std::fma(cell, count, 0.);
            terms[n++] = shift;
            terms[n++] = std::fma(cell, count, -shift);
        }
        const int count = n;
        for (int k = 0; k < count; ++k)
        {
            const double value = std::scalbn(terms[k], -exponent);
            terms[k] = std::fma(value, scale, 0.);
            const double low = std::fma(value, scale, -terms[k]);
            if (low != 0.)
                terms[n++] = low;
        }
        for (int k = 0; k < n; ++k)
        {
            add_product(terms[k], terms[k]);
            for (int l = 0; l < k; ++l)
                add_product(2. * terms[k], terms[l]);
        }
    }
    add_product(-radius, radius);
    add_product(-2. * radius, tail);
    add_product(-tail, tail);
    return size == 0 || parts[size - 1] < 0.;
}

class XtbCutoff
{
  public:
    XtbCutoff(double cutoff, double scale)
    {
        // Keep both parts of the unit conversion. The rounded product alone
        // can equal a bond length even when the physical cutoff is shorter.
        const double converted = std::fma(cutoff, scale, 0.);
        const double error = std::fma(cutoff, scale, -converted);
        radius_ = std::frexp(converted, &exponent_);
        tail_ = std::scalbn(error, -exponent_);
    }

    [[nodiscard]] bool contains(const Gfn2Position& a, const Gfn2Position& b, const Box& box, double scale) const
    {
        return within_cutoff(a, b, box, scale, exponent_, radius_, tail_);
    }

  private:
    int exponent_ = 0;
    double radius_, tail_;
};
} // namespace ATV::cpu::semiempirical::internal
