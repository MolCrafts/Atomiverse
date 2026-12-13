#pragma once

#include "atomiverse/core/planewave/dispersion.h"
#include <cmath>
#include <cfloat>
#include <stdexcept>

#ifdef __CUDACC__
#define ATV_D3_HD __host__ __device__
#else
#define ATV_D3_HD
#endif

namespace ATV::pw::internal::d3 {
inline constexpr double pair_cutoff2 = 9000;
inline constexpr double coordination_cutoff = 40;
inline constexpr double coordination_cutoff2 =
    coordination_cutoff * coordination_cutoff;

struct Coordination {
    double weight, slope;
};

ATV_D3_HD inline Coordination coordination(double covalent, double squared) {
    const double distance = std::sqrt(squared);
    const double weight = 1 / (1 + std::exp(-16 * (covalent / distance - 1)));
    return {weight, -16 * covalent * weight * (1 - weight) / (squared * distance)};
}

struct Coefficient {
    double value, first, second;
};
struct Term {
    double energy;
    double derivative[3];
};

struct Element {
    double covalent, moment;
    int count;
    double reference[3];
};

ATV_D3_HD inline Element element(int number) {
    constexpr Element hydrogen{0.80628308, 2.00734898, 2, {0.9118, 0}};
    constexpr Element oxygen{1.58736983, 2.59361680, 3, {0, 0.9925, 1.9887}};
    if (number == 1)
        return hydrogen;
    if (number == 8)
        return oxygen;
#ifdef __CUDA_ARCH__
    __trap();
    return {};
#else
    throw std::invalid_argument("PW D3 requires H or O atomic numbers");
#endif
}

ATV_D3_HD inline double cube(double value) { return value * value * value; }

ATV_D3_HD inline double radius(int left, int right) {
    return (left == right ? (left == 1 ? 2.1823 : 2.4817) : 2.1768)
           / 0.52917726;
}

ATV_D3_HD inline Coefficient interpolate(int left, int right, double cn_left,
                                         double cn_right) {
    const bool reverse = left > right;
    if (reverse) {
        const double temp = cn_left;
        cn_left = cn_right;
        cn_right = temp;
        const int number = left;
        left = right;
        right = number;
    }
    constexpr double hh[] = {3.0267, 4.7379, 4.7379, 7.5916};
    constexpr double ho[] = {6.7180, 6.0575, 5.3717, 10.2371, 9.1812, 8.0848};
    constexpr double oo[] = {15.5059, 14.0764, 12.6277, 14.0764, 12.8161,
                             11.5009, 12.6277, 11.5009, 10.3708};
    const auto& lhs = element(left);
    const auto& rhs = element(right);
    const auto* values = left == 8 ? oo : right == 8 ? ho : hh;
    double nearest = DBL_MAX, fallback = 0;
    Coefficient total{}, weight{};
    for (int row = 0; row < lhs.count; ++row) {
        for (int col = 0; col < rhs.count; ++col) {
            const double dx = cn_left - lhs.reference[row];
            const double dy = cn_right - rhs.reference[col];
            const double distance = dx * dx + dy * dy;
            const double value = values[row * rhs.count + col];
            if (distance < nearest) {
                nearest = distance;
                fallback = value;
            }
            const double factor = std::exp(-4 * distance);
            weight.value += factor;
            weight.first -= 8 * dx * factor;
            weight.second -= 8 * dy * factor;
            total.value += factor * value;
            total.first -= 8 * dx * factor * value;
            total.second -= 8 * dy * factor * value;
        }
    }
    if (weight.value < 1e-99)
        return {fallback, 0, 0};
    const double value = total.value / weight.value;
    Coefficient result{value,
                       (total.first - value * weight.first) / weight.value,
                       (total.second - value * weight.second) / weight.value};
    return reverse ? Coefficient{value, result.second, result.first} : result;
}

ATV_D3_HD inline Term pair(D3Damping damping, double squared, double radius,
                           double ratio) {
    const double sixth = cube(squared), eighth = sixth * squared;
    if (damping == D3Damping::bj) {
        const double length = 0.4289 * std::sqrt(ratio) + 4.4407;
        const double shift = length * length;
        const double inv6 = 1 / (sixth + cube(shift));
        const double inv8 = 1 / (eighth + cube(shift) * shift);
        const double scale = 0.7875 * ratio;
        return {-inv6 - scale * inv8,
                {(3 * sixth * inv6 * inv6 + 4 * scale * eighth * inv8 * inv8)
                 / squared}};
    }
    const double base = radius * radius / squared;
    const double scaled = base * 1.217 * 1.217;
    const double fourth = base * cube(base);
    const double damp6 = 1 / (1 + 6 * scaled * cube(scaled) * cube(scaled));
    const double damp8 = 1 / (1 + 6 * fourth * fourth);
    const double term6 = damp6 / sixth, term8 = 0.722 * ratio * damp8 / eighth;
    return {-term6 - term8,
            {(term6 * (7 * damp6 - 4) + term8 * (8 * damp8 - 4)) / squared}};
}

ATV_D3_HD inline Term triangle(double first, double second, double third,
                               double radius_product) {
    const double product = first * second * third;
    const double scale = 1 / (product * std::sqrt(product));
    const double ratio =
        radius_product * radius_product / (product * cube(0.75 * 0.75));
    const double power = ratio * ratio * std::cbrt(ratio * ratio);
    const double damping = 1 / (1 + 6 * power);
    const double edges[] = {first, second, third};
    const double opposite[] = {second + third - first, first + third - second,
                               first + second - third};
    const double numerator = opposite[0] * opposite[1] * opposite[2];
    const double angle = 1 + 0.375 * numerator / product;
    Term result{scale * damping * angle, {}};
    for (int axis = 0; axis < 3; ++axis) {
        const double other = opposite[(axis + 1) % 3];
        const double last = opposite[(axis + 2) % 3];
        const double slope = opposite[axis] * (other + last) - other * last;
        result.derivative[axis] =
            scale * damping
            * (0.375 * (slope - numerator / edges[axis]) / product
               + angle * ((8.0 / 3) * (1 - damping) - 1.5) / edges[axis]);
    }
    return result;
}

} // namespace ATV::pw::internal::d3
#undef ATV_D3_HD
